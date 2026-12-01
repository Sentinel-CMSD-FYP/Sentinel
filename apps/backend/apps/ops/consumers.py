"""``/ws/v1/sites/{siteId}/live/`` (SRS 3.2): the server pushes, the client never polls.

The access token comes as the ``token`` query parameter (a browser WebSocket cannot set an
Authorization header). Client messages: ``{"type": "subscribe", "channels": [...]}``,
``{"type": "unsubscribe", "channels": [...]}`` and ``{"type": "ping"}``. The first
subscription to ``CELLS`` is answered with a ``snapshot``; ``ZONES``, ``DRONES``, ``ALERTS``,
``SUGGESTIONS`` and ``HEALTH`` get their current state the same way. A refused token is
accepted and then closed with code 4401. A role without cell ticks gets a ``pong`` every
``HEARTBEAT_S`` seconds, and a deactivated account is closed within ``RECHECK_S``.

Roles: the IT role sees no crowd data (SRS 2.4), so it may subscribe to ``HEALTH`` only; the
drone operator gets no suggestions.
"""

from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qs

from asgiref.sync import sync_to_async
from channels.generic.websocket import AsyncWebsocketConsumer

from . import constants as C
from .hub import CHANNELS, Client, hub

HEARTBEAT_S = 2.0
RECHECK_S = 10.0

ALLOWED = {
    C.COORDINATOR: set(CHANNELS),
    C.ADMINISTRATOR: set(CHANNELS),
    C.DRONE_OPERATOR: {"CELLS", "ZONES", "DRONES", "ALERTS", "HEALTH"},
    C.IT: {"HEALTH"},
}


def _authenticate(token: str):
    from .auth import ApiError, read_token

    try:
        return read_token(token, "access")
    except ApiError:
        return None


def _is_active(user_id: str) -> bool:
    from . import models as M

    return M.Account.objects.filter(user_id=user_id, active=True).exists()


def _initial(channel: str, role: str) -> list[dict]:
    from . import models as M
    from .engine import get_engine

    engine = get_engine()
    if channel == "CELLS" and engine:
        return [{"type": "snapshot", "payload": engine.snapshot()}]
    if channel == "ZONES" and engine:
        return [{"type": "zone.update", "payload": z} for z in engine.snapshot()["zones"]]
    if channel == "DRONES" and engine:
        return [{"type": "drone.update", "payload": d} for d in engine.snapshot()["drones"]]
    if channel == "HEALTH" and engine and engine.health:
        return [{"type": "health.update", "payload": engine.health}]
    if channel == "ALERTS":
        return [{"type": "alert.raised", "payload": a.wire()} for a in
                M.Alert.objects.filter(status__in=("OPEN", "ACKNOWLEDGED")).order_by("raised_at")]
    if channel == "SUGGESTIONS":
        out = []
        for a in M.Alert.objects.filter(status__in=("OPEN", "ACKNOWLEDGED")):
            rows = [s.wire() for s in a.suggestions.all()]
            if rows:
                out.append({"type": "suggestion.created", "payload": rows})
        return out
    return []


class LiveConsumer(AsyncWebsocketConsumer):
    async def connect(self) -> None:
        query = parse_qs(self.scope.get("query_string", b"").decode())
        token = (query.get("token") or [""])[0]
        account = await sync_to_async(_authenticate)(token) if token else None
        site_id = self.scope["url_route"]["kwargs"]["site_id"]
        from .seed import SITE_ID

        if account is None or site_id != SITE_ID:
            # Accept first: a close before the accept reaches a browser as 1006, so it could
            # not tell an expired token (renew it) from a server that is down.
            await self.accept()
            await self.close(code=4401 if account is None else 4404)
            return
        self.user_id = account.user_id
        self.role = account.role
        self.client = Client(asyncio.get_running_loop(), ALLOWED.get(account.role, set()))
        hub.add(self.client)
        await self.accept()
        self.sender = asyncio.create_task(self._send_loop())
        self.watcher = asyncio.create_task(self._watch_loop())

    async def disconnect(self, code) -> None:
        client = getattr(self, "client", None)
        if client:
            hub.remove(client)
        for task in (getattr(self, "sender", None), getattr(self, "watcher", None)):
            if task:
                task.cancel()

    async def receive(self, text_data=None, bytes_data=None) -> None:
        if not hasattr(self, "client"):  # refused: the close is on its way
            return
        try:
            msg = json.loads(text_data or "{}")
        except json.JSONDecodeError:
            return
        kind = msg.get("type")
        if kind == "ping":
            await self.send(json.dumps({"type": "pong"}))
            return
        wanted = [c for c in msg.get("channels") or [] if c in CHANNELS]
        if kind == "subscribe":
            for channel in wanted:
                if channel not in self.client.allowed or channel in self.client.channels:
                    continue
                self.client.channels.add(channel)
                for m in await sync_to_async(_initial)(channel, self.role):
                    await self.send(json.dumps(m))
        elif kind == "unsubscribe":
            self.client.channels.difference_update(wanted)

    async def _send_loop(self) -> None:
        while True:
            msg = await self.client.queue.get()
            if msg is None or self.client.overflow:
                await self.close(code=4408)
                return
            await self.send(json.dumps(msg))

    async def _watch_loop(self) -> None:
        """Proves the server is alive to roles that get no cell ticks, and drops an account
        that was deactivated while connected."""
        loop = asyncio.get_running_loop()
        checked = loop.time()
        while True:
            await asyncio.sleep(HEARTBEAT_S)
            if "CELLS" not in self.client.allowed:
                await self.send(json.dumps({"type": "pong"}))
            if loop.time() - checked >= RECHECK_S:
                checked = loop.time()
                if not await sync_to_async(_is_active)(self.user_id):
                    await self.close(code=4401)
                    return
