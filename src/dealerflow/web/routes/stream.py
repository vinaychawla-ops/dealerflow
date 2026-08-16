"""Server-sent events endpoint.

One long-lived response per browser tab. See :mod:`dealerflow.web.events` for why SSE rather
than WebSockets, and how the watch loop's writes reach this process.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ..deps import get_broker, require_session

router = APIRouter(dependencies=[Depends(require_session)], tags=["stream"])


@router.get("/events")
async def events(request: Request) -> Any:
    """Stream snapshot and alert events to the browser."""
    broker = get_broker(request)
    queue = broker.subscribe()
    return StreamingResponse(
        broker.stream(queue),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            # Tells nginx not to buffer the response, which would otherwise hold every event
            # until the connection closed and make live updates appear broken.
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
