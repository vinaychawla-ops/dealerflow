#!/usr/bin/env bash
# Back up the dealerflow snapshot store.
#
# Uses SQLite's own `.backup` command rather than copying the file. A plain `cp` of a live
# WAL-mode database can capture a torn state — the main file without its write-ahead log — and
# the corruption only surfaces later, when you try to restore. `.backup` takes a consistent
# snapshot while the watch loop keeps writing.
#
#   ./deploy/backup.sh                    # into ./backups
#   ./deploy/backup.sh /mnt/backups 30    # custom dir, keep 30 days
#
# Restore:
#   docker compose stop web watch
#   gunzip -c backups/dealerflow-YYYYmmdd-HHMMSS.db.gz > restored.db
#   docker run --rm -v dealerflow_data:/d -v "$PWD":/b alpine \
#       sh -c 'cp /b/restored.db /d/dealerflow.db'
#   docker compose start web watch

set -euo pipefail

BACKUP_DIR="${1:-./backups}"
RETAIN_DAYS="${2:-14}"
CONTAINER="${DEALERFLOW_CONTAINER:-dealerflow-web}"
DB_PATH="${DEALERFLOW_DB_PATH:-/app/data/dealerflow.db}"

mkdir -p "$BACKUP_DIR"
STAMP=$(date -u +%Y%m%d-%H%M%S)
TARGET="$BACKUP_DIR/dealerflow-$STAMP.db"

if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  echo "error: container '$CONTAINER' is not running" >&2
  exit 1
fi

echo "backing up $CONTAINER:$DB_PATH"
docker exec "$CONTAINER" python - "$DB_PATH" <<'PY' > "$TARGET"
import sqlite3, sys, tempfile, pathlib
src = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
    dst = sqlite3.connect(tmp.name)
    src.backup(dst)          # consistent snapshot, safe against concurrent writers
    dst.close()
    sys.stdout.buffer.write(pathlib.Path(tmp.name).read_bytes())
PY

gzip -f "$TARGET"
echo "wrote $TARGET.gz ($(du -h "$TARGET.gz" | cut -f1))"

# Verify the backup actually opens before trusting it. An unverified backup is a guess.
gunzip -c "$TARGET.gz" > /tmp/df-verify.db
if python3 -c "
import sqlite3, sys
conn = sqlite3.connect('/tmp/df-verify.db')
n = conn.execute('SELECT COUNT(*) FROM snapshots').fetchone()[0]
assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
print(f'  verified: {n} snapshots, integrity ok')
" 2>/dev/null; then :; else
  echo "  WARNING: backup failed verification" >&2
  rm -f /tmp/df-verify.db
  exit 1
fi
rm -f /tmp/df-verify.db

find "$BACKUP_DIR" -name 'dealerflow-*.db.gz' -mtime "+$RETAIN_DAYS" -print -delete
