# Deploying dealerflow to a VPS

Docker Compose behind nginx, with TLS. Assumes a fresh Debian/Ubuntu host, a domain pointed at
it, and Docker installed.

The whole deployment is three containers: **web** (reads the store and serves the UI), **watch**
(fetches on a schedule and writes the store), and **nginx** (TLS and the only published port).

---

## 1. Prepare the host

```bash
# Docker + compose plugin
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker "$USER" && newgrp docker

# Firewall: only SSH and HTTP(S). The app port is never published to the host.
sudo ufw allow OpenSSH && sudo ufw allow 80,443/tcp && sudo ufw enable
```

## 2. Get the code and configure

```bash
git clone <your-repo> dealerflow && cd dealerflow
cp config.example.yaml config.yaml
cp alerts.example.yaml alerts.yaml
cp deploy/.env.example .env
```

Generate the two web secrets — **this is the step that makes the deployment safe**:

```bash
docker run --rm -it $(docker build -q .) dealerflow hash-password
```

Paste both values into `.env`:

```ini
DEALERFLOW_WEB__PASSWORD_HASH='scrypt$32768$8$1$...'
DEALERFLOW_WEB__SECRET_KEY='...'
DEALERFLOW_WEB__SECURE_COOKIES=true
```

Without a password hash the app **refuses to start** on a non-loopback address. That refusal is
deliberate: the most likely deployment mistake is copying the local command onto a server, and
it should fail loudly rather than quietly publishing everything.

`DEALERFLOW_WEB__SECURE_COOKIES=true` marks the session cookie HTTPS-only. Set it *after* TLS
works — with it on and no TLS, the cookie is never sent and login appears to silently fail.

## 3. Certificates

```bash
mkdir -p deploy/certs
sudo certbot certonly --standalone -d flow.example.com   # stop nginx first if it is running
sudo cp /etc/letsencrypt/live/flow.example.com/{fullchain,privkey}.pem deploy/certs/
sudo chown "$USER" deploy/certs/*.pem
```

Set your hostname in `deploy/nginx/nginx.conf` (replace `server_name _;`), then renew on a
schedule:

```cron
0 3 * * 1 certbot renew --quiet --deploy-hook 'cp /etc/letsencrypt/live/flow.example.com/*.pem /home/you/dealerflow/deploy/certs/ && docker compose -f /home/you/dealerflow/compose.yml restart nginx'
```

For a private/internal host, a self-signed cert works:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 825 \
  -keyout deploy/certs/privkey.pem -out deploy/certs/fullchain.pem -subj "/CN=flow.internal"
```

## 4. Start

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f web
```

Seed the store so the UI has something to show — the web app deliberately never fetches on page
load:

```bash
docker compose exec watch dealerflow snapshot
```

Then open `https://flow.example.com`.

---

## Operating it

```bash
docker compose logs -f web watch        # follow (JSON-formatted in the deployment)
docker compose restart web              # after a config change
docker compose up -d --build            # after a code change
docker compose exec watch dealerflow store-info
docker compose exec watch dealerflow analyze SPX --no-charts
./deploy/backup.sh                      # verified, consistent SQLite backup
```

Back up nightly:

```cron
30 2 * * * cd /home/you/dealerflow && ./deploy/backup.sh /var/backups/dealerflow 30 >> /var/log/dealerflow-backup.log 2>&1
```

`backup.sh` uses SQLite's `.backup` API rather than copying the file: a `cp` of a live WAL-mode
database can capture the main file without its write-ahead log, and that corruption only
surfaces when you try to restore. The script also verifies each backup opens and passes an
integrity check before rotating old ones out.

---

## Why it is arranged this way

**The web app reads; the watch loop writes.** Fetching an SPX chain is ~1.3 s and ~13 MB. If
page loads fetched, a few open tabs would turn your VPS into an abusive scraper against a free
CDN. Instead `watch` ingests on a schedule and the UI recomputes from the store — 0.49 s of pure
maths, cached per snapshot. Manual refresh exists but is rate limited per symbol.

**One worker, deliberately.** The refresh rate limiter is in-process. With N uvicorn workers you
would get N times the upstream traffic. Scale by raising the watch interval, not the worker
count; a single worker handles this workload comfortably because the payloads are kilobytes.

**SQLite is the right database here.** One writer, small data, no server to operate or back up
separately. WAL mode plus a busy timeout handles the web/watch overlap. Postgres would add an
operational component for no benefit at this scale.

**nginx overwrites `X-Forwarded-For`.** The app uses it as the rate-limit key. Appending would
let a client inject a value, rotate it, and defeat the throttle.

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `refusing to serve on 0.0.0.0 without authentication` | `DEALERFLOW_WEB__PASSWORD_HASH` is unset in `.env`. Working as intended. |
| Login redirects back to the login page | `SECURE_COOKIES=true` without working TLS, so the cookie is never returned. Fix TLS or set it false. |
| Logged out on every restart | `DEALERFLOW_WEB__SECRET_KEY` is unset, so sessions are signed with an ephemeral key. |
| Charts blank, console shows CSP errors | Assets were not vendored. Rebuild the image — vendoring happens at build time. |
| "No stored snapshot" everywhere | The store is empty. `docker compose exec watch dealerflow snapshot`. |
| Live dot stays grey | SSE is being buffered. Check nginx has `proxy_buffering off` on `/events`. |
| `database is locked` in the logs | Long-running writer. WAL and a 30 s busy timeout are already set; check for a stuck prune or an external process holding the file. |
| Store growing quickly | ~4 MB per SPX snapshot. Lower `retain_snapshot_days` and run `dealerflow prune`, or disable the Parquet mirror. |
| nginx `502` | `web` is unhealthy. `docker compose logs web`; the healthcheck hits `/healthz`. |
| Watch loop idle all day | `market_hours_only` is on and the market is closed. Expected. |

---

## Hardening beyond the defaults

The defaults are appropriate for a single operator on a private host. If the host is more
exposed:

1. **Put it behind a VPN or an IP allow-list.** This app has one password and no MFA. The
   cheapest large security win is not exposing it to the internet at all.
2. **Add fail2ban** on the nginx access log for repeated 401s at `/login`. The app already
   throttles per IP with exponential backoff, but stopping the traffic earlier is better.
3. **Pin the image digest** in `compose.yml` rather than tracking `nginx:1.27-alpine`.
4. **Read-only root filesystem**: add `read_only: true` plus `tmpfs: [/tmp]` to the app
   services. They only need write access to the mounted volumes.
5. **Rotate the session key** periodically; it invalidates all sessions, which is the point.
6. **Watch the disk.** The store grows a few MB per snapshot per symbol; set an alert well
   before the volume fills, because a full disk corrupts SQLite writes.

## What this deployment is not

It is a single-operator tool on a single host. There is no multi-tenancy, no user accounts, no
role separation, and no horizontal scaling. Adding users means adding a real identity model —
do not approximate it by sharing the one password.
