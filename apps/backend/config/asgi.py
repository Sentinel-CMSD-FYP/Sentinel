"""ASGI entry point: HTTP (the whole API) and the site map WebSocket (``apps.ops``).

Run it with ``uvicorn config.asgi:application`` (``runserver`` serves HTTP only).
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

django_app = get_asgi_application()  # sets Django up before the consumers are imported

from channels.routing import ProtocolTypeRouter, URLRouter  # noqa: E402

from apps.ops.urls import websocket_urlpatterns  # noqa: E402

if os.environ.get("SENTINEL_ENGINE") == "1":
    # Only the web server process runs the engine; it starts the drone stream workers, which
    # are separate processes and never load this file.
    from apps.ops.engine import start_engine  # noqa: E402

    start_engine()

application = ProtocolTypeRouter({
    "http": django_app,
    "websocket": URLRouter(websocket_urlpatterns),
})
