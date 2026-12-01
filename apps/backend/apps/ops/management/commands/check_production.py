"""Refuse to serve the site from outside while it is still set up for local testing.

``infra/pc/site_server.sh`` runs this when ``DJANGO_DEBUG`` is 0. It fails when DEBUG is on, the
secret key is the development one, the unauthenticated Tier 1 API is mounted, no allowed origin
is https, or an active account still accepts the seed password.
"""

from __future__ import annotations

from django.conf import settings
from django.contrib.auth.hashers import check_password
from django.core.management.base import BaseCommand, CommandError

from apps.ops import models as M
from apps.ops.seed import SEED_PASSWORD


def problems() -> list[str]:
    out = []
    if settings.DEBUG:
        out.append("DJANGO_DEBUG is not 0")
    if settings.SECRET_KEY == "dev-only-insecure-key" or len(settings.SECRET_KEY) < 40:
        out.append("DJANGO_SECRET_KEY is missing or shorter than 40 characters")
    if settings.TIER1_API:
        out.append("SENTINEL_TIER1_API is 1: the Tier 1 API has no sign in")
    if not any(o.startswith("https://") for o in settings.CORS_ALLOWED_ORIGINS) and \
            not settings.CORS_ALLOWED_ORIGIN_REGEXES:
        out.append("CORS_ALLOWED_ORIGINS has no https origin (the deployed frontend)")
    weak = [a.username for a in M.Account.objects.filter(active=True)
            if check_password(SEED_PASSWORD, a.password)]
    if weak:
        out.append(f"accounts still on the seed password: {', '.join(sorted(weak))} "
                   "(run manage.py set_passwords)")
    return out


class Command(BaseCommand):
    help = "Check the settings and accounts before the backend is reachable from outside."

    def handle(self, *args, **options):
        found = problems()
        if found:
            raise CommandError("not ready for production:\n  " + "\n  ".join(found))
        self.stdout.write("production check passed")
