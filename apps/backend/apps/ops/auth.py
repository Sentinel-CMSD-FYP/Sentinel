"""Sign in, tokens and role checks (FR10), and the SRS 3.4 error envelope.

Tokens are signed with the Django secret (``django.core.signing``), so no token table is
needed: an access token lives one hour, a refresh token twelve. A token names the account; the
account is looked up on every request, so a deactivated account stops working at once.
"""

from __future__ import annotations

import functools
import secrets
from datetime import datetime, timedelta, timezone

from django.core import signing
from django.http import JsonResponse

from . import models as M

ACCESS_S = 60 * 60
REFRESH_S = 12 * 60 * 60
_SALTS = {"access": "sentinel.ops.access", "refresh": "sentinel.ops.refresh"}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.field = status, code, message, field

    def response(self) -> JsonResponse:
        body = {"code": self.code, "message": self.message,
                "requestId": f"req_{secrets.token_hex(6)}"}
        if self.field:
            body["field"] = self.field
        return JsonResponse({"error": body}, status=self.status)


def make_token(user_id: str, kind: str) -> str:
    return signing.dumps({"u": user_id, "n": secrets.token_hex(4)}, salt=_SALTS[kind])


def read_token(token: str, kind: str) -> M.Account:
    max_age = ACCESS_S if kind == "access" else REFRESH_S
    try:
        data = signing.loads(token, salt=_SALTS[kind], max_age=max_age)
    except signing.SignatureExpired:
        raise ApiError(401, "TOKEN_EXPIRED", "The session has expired. Sign in again.") from None
    except signing.BadSignature:
        raise ApiError(401, "UNAUTHENTICATED", "Sign in to use this.") from None
    account = M.Account.objects.filter(user_id=data.get("u"), active=True).first()
    if account is None:
        raise ApiError(401, "UNAUTHENTICATED", "Sign in to use this.")
    return account


def session_for(account: M.Account) -> dict:
    expires = datetime.now(timezone.utc) + timedelta(seconds=ACCESS_S)
    return {"user": account.wire(), "accessToken": make_token(account.user_id, "access"),
            "refreshToken": make_token(account.user_id, "refresh"),
            "expiresAt": M.iso(expires)}


def account_of(request) -> M.Account:
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        raise ApiError(401, "UNAUTHENTICATED", "Sign in to use this.")
    return read_token(header[7:].strip(), "access")


def require(*roles: str):
    """View decorator: the caller must hold one of ``roles`` (all roles when none are given).

    The view receives the account as ``request.account``. Any ApiError raised inside becomes the
    SRS error envelope.
    """
    def wrap(view):
        @functools.wraps(view)
        def inner(request, *args, **kwargs):
            try:
                request.account = account_of(request)
                if roles and request.account.role not in roles:
                    raise ApiError(403, "FORBIDDEN", "Your role does not allow this.")
                return view(request, *args, **kwargs)
            except ApiError as e:
                return e.response()
        return inner
    return wrap


def public(view):
    @functools.wraps(view)
    def inner(request, *args, **kwargs):
        try:
            return view(request, *args, **kwargs)
        except ApiError as e:
            return e.response()
    return inner
