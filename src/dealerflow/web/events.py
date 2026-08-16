"""Server-sent events: push the browser when something changes.

Why SSE and not WebSockets
--------------------------
The traffic is one-directional (server → browser) and low volume: "a new snapshot landed",
"an alert fired". SSE is a plain HTTP response that reconnects automatically, survives proxies
without an Upgrade handshake, and needs about fifteen lines of nginx config rather than a
WebSocket-aware upstream block. WebSockets would buy bidirectionality this app has no use for.

The watch loop and the web app are separate processes
-----------------------------------------------------
In the Docker Compose deployment, ``dealerflow watch`` runs in its own container. It cannot
call into the web process's memory to publish an event, so the web app **polls the store's
latest snapshot id** on a short interval and publishes when it changes. That is a deliberate
trade: a few cheap indexed SELECTs per minute in exchange for not needing a message broker,
a shared queue, or an inter-process channel in a single-operator tool.

In-process publishing (:meth:`EventBroker.publish`) is still used for events the web app
itself causes, such as a manual refresh, so those appear instantly rather than on the next poll.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from ..logging_setup import get_logger
from ..marketcal import now_utc

__all__ = ["EventBroker", "ServerEvent"]

log = get_logger(__name__)


@dataclass(frozen=True)
class ServerEvent:
    """One SSE message."""

    event: str
    data: Dict[str, Any]

    def encode(self) -> str:
        """Wire format: an ``event:`` line, a ``data:`` line, and a blank line."""
        payload = json.dumps(self.data, default=str)
        return f"event: {self.event}\ndata: {payload}\n\n"


@dataclass
class EventBroker:
    """Fan-out of events to every connected browser.

    Each subscriber gets a bounded queue. A slow or stalled client fills its queue and then has
    events **dropped** rather than applying backpressure to the publisher — one wedged browser
    tab must never stall the watch-poller or another user's stream. The client re-syncs on its
    next successful event because every payload carries the current snapshot id.
    """

    queue_size: int = 16
    _subscribers: Set[asyncio.Queue[ServerEvent]] = field(default_factory=set)
    _latest_ids: Dict[str, int] = field(default_factory=dict)
    _poll_task: Optional[asyncio.Task[None]] = None

    def subscribe(self) -> asyncio.Queue[ServerEvent]:
        queue: asyncio.Queue[ServerEvent] = asyncio.Queue(maxsize=self.queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[ServerEvent]) -> None:
        self._subscribers.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def publish(self, event: ServerEvent) -> None:
        """Fan an event out to all subscribers. Never blocks, never raises."""
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                log.debug("dropping event for a slow SSE subscriber")

    async def stream(self, queue: asyncio.Queue[ServerEvent]) -> AsyncIterator[str]:
        """Yield encoded SSE frames, with a heartbeat to keep proxies from timing out."""
        yield ServerEvent("connected", {"at": now_utc().isoformat()}).encode()
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                except asyncio.TimeoutError:
                    # A comment frame. nginx and most proxies close an idle response after
                    # 60s; this keeps the connection warm without a visible event.
                    yield ": keep-alive\n\n"
                    continue
                yield event.encode()
        except asyncio.CancelledError:  # client disconnected
            raise
        finally:
            self.unsubscribe(queue)

    # ------------------------------------------------------------------ polling
    async def watch_store(self, service: Any, symbols: List[str], interval: float = 15.0) -> None:
        """Poll the store for new snapshots and publish when one appears.

        Runs for the lifetime of the app. Errors are logged and swallowed: a transient store
        problem must not kill the poller and silently stop all live updates.
        """
        # Prime the baseline so we do not announce every symbol on startup.
        for symbol in symbols:
            try:
                current = await service.latest_snapshot_id(symbol)
            except Exception:
                current = None
            if current is not None:
                self._latest_ids[symbol.upper()] = current

        while True:
            try:
                await asyncio.sleep(interval)
                if not self._subscribers:
                    continue  # nobody is listening; skip the queries entirely
                for symbol in symbols:
                    key = symbol.upper()
                    current = await service.latest_snapshot_id(key)
                    if current is None or self._latest_ids.get(key) == current:
                        continue
                    self._latest_ids[key] = current
                    log.info("new snapshot for %s (id=%s) — notifying browsers", key, current)
                    self.publish(
                        ServerEvent(
                            "snapshot",
                            {
                                "underlying": key,
                                "snapshot_id": current,
                                "at": now_utc().isoformat(),
                            },
                        )
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("snapshot poller error: %s", exc)

    def note_snapshot(self, symbol: str, snapshot_id: int) -> None:
        """Record a snapshot id we already published, so the poller does not repeat it."""
        self._latest_ids[symbol.upper()] = snapshot_id
