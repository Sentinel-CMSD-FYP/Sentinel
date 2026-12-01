from django.apps import AppConfig


class OpsConfig(AppConfig):
    """The site map backend of apps/web: SRS REST API, live engine and WebSocket.

    The live engine is started by the web server's entry point (config/asgi.py, with
    SENTINEL_ENGINE=1), never here: stream workers and management commands load this app too,
    and each of them would start an engine of its own.
    """

    name = "apps.ops"
    default_auto_field = "django.db.models.BigAutoField"
