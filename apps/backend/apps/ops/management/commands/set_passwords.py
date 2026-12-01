"""Give accounts new random passwords and write them to a file only the owner can read.

    manage.py set_passwords --out ~/.sentinel/site_passwords.txt [--users a.rahman s.iqbal]

Without ``--users`` every active account gets a new password. The file gets one
``username role password`` line per account and mode 600; keep it outside the repository.
Passwords are stored hashed, so this file is the only copy.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from django.conf import settings
from django.contrib.auth.hashers import make_password
from django.core.management.base import BaseCommand, CommandError

from apps.ops import models as M


def new_password() -> str:
    return secrets.token_urlsafe(12)  # 16 characters, about 96 bits


class Command(BaseCommand):
    help = "Set new random passwords and write them to a private file."

    def add_arguments(self, parser):
        parser.add_argument("--out", required=True, help="file for the new passwords")
        parser.add_argument("--users", nargs="*", help="usernames (default: every active one)")

    def handle(self, *args, out, users=None, **options):
        path = Path(out).expanduser().resolve()
        repo = Path(settings.REPO_ROOT).resolve()
        if path.is_relative_to(repo):
            raise CommandError(f"{path} is inside the repository; write it outside")
        accounts = M.Account.objects.filter(active=True) if not users else \
            M.Account.objects.filter(username__in=users)
        found = {a.username for a in accounts}
        missing = sorted(set(users or ()) - found)
        if missing:
            raise CommandError(f"unknown accounts: {missing}")
        if not found:
            raise CommandError("no account to change")
        lines = []
        for a in accounts.order_by("username"):
            pw = new_password()
            a.password = make_password(pw)
            a.save(update_fields=["password"])
            lines.append(f"{a.username} {a.role} {pw}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.chmod(path, 0o600)
        self.stdout.write(f"{len(lines)} passwords changed, written to {path}")
