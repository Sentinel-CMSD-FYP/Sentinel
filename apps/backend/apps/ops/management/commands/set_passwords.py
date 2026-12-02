"""Give accounts new random passwords and write them to a file only the owner can read.

    manage.py set_passwords --out ~/.sentinel/site_passwords.txt [--users a.rahman s.iqbal]
    manage.py set_passwords --from ~/.sentinel/site_passwords.txt

Without ``--users`` every active account gets a new random password. The file gets one
``username role password`` line per account and mode 600; keep it outside the repository.
Passwords are stored hashed, so this file is the only copy.

With ``--from FILE`` the passwords are the ones written in the file instead (the owner chose
them, for a demo): every line with ``username role password`` where the username is an account
is used, a later line replaces an earlier one for the same account, and every other line (notes,
blank lines) is ignored. A password under 8 characters is refused. Only usernames are printed.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from django.conf import settings
from django.contrib.auth.hashers import make_password
from django.core.management.base import BaseCommand, CommandError

from apps.ops import models as M


MIN_LENGTH = 8  # for a password chosen by a person (--from)


def read_chosen(path: Path, usernames: set[str]) -> tuple[dict[str, str], int]:
    """``({username: password}, ignored line count)`` from a file of ``username role password``."""
    chosen: dict[str, str] = {}
    ignored = 0
    for line in path.read_text().splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0] in usernames:
            chosen[parts[0]] = parts[2].strip()  # a later line wins
        elif line.strip():
            ignored += 1
    return chosen, ignored


def new_password() -> str:
    return secrets.token_urlsafe(12)  # 16 characters, about 96 bits


class Command(BaseCommand):
    help = "Set new random passwords and write them to a private file."

    def add_arguments(self, parser):
        parser.add_argument("--out", help="file for the new random passwords")
        parser.add_argument("--from", dest="source", help="file holding the passwords to set")
        parser.add_argument("--users", nargs="*", help="usernames (default: every active one)")

    def handle(self, *args, out=None, source=None, users=None, **options):
        if bool(out) == bool(source):
            raise CommandError("give exactly one of --out (random passwords) and --from (a file)")
        path = Path(out or source).expanduser().resolve()
        repo = Path(settings.REPO_ROOT).resolve()
        if path.is_relative_to(repo):
            raise CommandError(f"{path} is inside the repository; keep it outside")
        if source:
            return self.from_file(path)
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

    def from_file(self, path: Path) -> None:
        if not path.is_file():
            raise CommandError(f"{path} does not exist")
        accounts = {a.username: a for a in M.Account.objects.all()}
        chosen, ignored = read_chosen(path, set(accounts))
        if not chosen:
            raise CommandError("no line of the form: username role password for an account")
        short = sorted(u for u, pw in chosen.items() if len(pw) < MIN_LENGTH)
        if short:
            raise CommandError(f"password under {MIN_LENGTH} characters for: {', '.join(short)}")
        for username, pw in chosen.items():
            a = accounts[username]
            a.password = make_password(pw)
            a.save(update_fields=["password"])
        left = sorted(set(accounts) - set(chosen))
        self.stdout.write(f"{len(chosen)} passwords set from {path.name}: "
                          f"{', '.join(sorted(chosen))}; other lines ignored: {ignored}"
                          + (f"; unchanged: {', '.join(left)}" if left else ""))
