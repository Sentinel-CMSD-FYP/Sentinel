"""Hands the engine's messages (a plain thread) to the WebSocket clients (asyncio).

Each client registers its event loop, a queue and the channels it subscribed to; ``publish``
puts the message on every matching queue through ``call_soon_threadsafe``, so the engine never
waits on a slow client. A client that falls more than ``MAX_QUEUE`` messages behind is
disconnected; it reconnects and gets a fresh snapshot.
"""

from __future__ import annotations

import asyncio
import threading

MAX_QUEUE = 500
CHANNELS = ("CELLS", "ZONES", "DRONES", "ALERTS", "SUGGESTIONS", "OUTCOMES", "HEALTH")


class Client:
    def __init__(self, loop: asyncio.AbstractEventLoop, allowed: set[str]) -> None:
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.allowed = allowed
        self.channels: set[str] = set()
        self.overflow = False

    def offer(self, msg: dict) -> None:
        if self.queue.qsize() >= MAX_QUEUE:
            self.overflow = True
            self.queue.put_nowait(None)  # wakes the sender, which closes the socket
            return
        self.queue.put_nowait(msg)


class Hub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: set[Client] = set()

    def add(self, client: Client) -> None:
        with self._lock:
            self._clients.add(client)

    def remove(self, client: Client) -> None:
        with self._lock:
            self._clients.discard(client)

    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def publish(self, channel: str, msg: dict) -> None:
        with self._lock:
            clients = [c for c in self._clients if channel in c.channels]
        for c in clients:
            try:
                c.loop.call_soon_threadsafe(c.offer, msg)
            except RuntimeError:  # the client's loop is closed
                self.remove(c)


hub = Hub()
