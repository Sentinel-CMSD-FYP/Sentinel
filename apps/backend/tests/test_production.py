"""What a deployed backend (DJANGO_DEBUG=0, behind the tunnel) refuses or hides."""

import importlib
import json
import stat

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import override_settings
from django.urls import clear_url_caches

from apps.ops import models as M
from apps.ops import seed
from apps.ops.management.commands.check_production import problems


@pytest.fixture
def site(db):
    return seed.seed()


def login(client, user, pw):
    return client.post("/api/v1/auth/login", json.dumps({"username": user, "password": pw}),
                       content_type="application/json")


def test_repeated_wrong_passwords_lock_that_username(client, site):
    for _ in range(5):
        assert login(client, "s.iqbal", "wrong").status_code == 401
    r = login(client, "s.iqbal", seed.SEED_PASSWORD)  # even the right one, for a while
    assert r.status_code == 429 and r.json()["error"]["code"] == "TOO_MANY_ATTEMPTS"
    assert login(client, "a.rahman", seed.SEED_PASSWORD).status_code == 200


def test_a_good_sign_in_resets_the_count(client, site):
    for _ in range(4):
        login(client, "s.iqbal", "wrong")
    assert login(client, "s.iqbal", seed.SEED_PASSWORD).status_code == 200
    for _ in range(4):
        assert login(client, "s.iqbal", "wrong").status_code == 401


def test_one_address_trying_many_usernames_is_stopped(client, site):
    for i in range(20):
        login(client, f"guess{i}", "x")
    assert login(client, "a.rahman", seed.SEED_PASSWORD).status_code == 429


def test_set_passwords_writes_a_private_file_and_the_old_password_stops(client, site, tmp_path,
                                                                        settings):
    settings.REPO_ROOT = tmp_path / "repo"
    out = tmp_path / "secrets" / "pw.txt"
    call_command("set_passwords", "--out", str(out))
    lines = [ln.split() for ln in out.read_text().splitlines()]
    active = {a.username for a in M.Account.objects.filter(active=True)}
    assert {ln[0] for ln in lines} == active and all(len(ln[2]) >= 16 for ln in lines)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    user, _, pw = lines[0]
    assert login(client, user, seed.SEED_PASSWORD).status_code == 401
    assert login(client, user, pw).status_code == 200


def test_set_passwords_refuses_a_file_inside_the_repository(site, tmp_path, settings):
    settings.REPO_ROOT = tmp_path
    with pytest.raises(CommandError, match="inside the repository"):
        call_command("set_passwords", "--out", str(tmp_path / "pw.txt"))


def test_set_passwords_from_a_file_uses_the_last_line_per_account_and_prints_no_password(
        client, site, tmp_path, settings, capsys):
    settings.REPO_ROOT = tmp_path / "repo"
    f = tmp_path / "secrets" / "pw.txt"
    f.parent.mkdir()
    f.write_text("a.rahman coordinator oldpassword1\ns.iqbal administrator keepme-123\n\n"
                 "some note about the new passwords we chose\n"
                 "a.rahman coordinator Newer-pass-15\nk.javed coordinator Another-pass-9\n")
    call_command("set_passwords", "--from", str(f))
    out = capsys.readouterr().out
    assert "a.rahman" in out and "3 passwords set" in out and "other lines ignored: 1" in out \
        and "unchanged: m.tariq, n.hassan" in out
    for secret in ("oldpassword1", "keepme-123", "Newer-pass-15", "Another-pass-9"):
        assert secret not in out
    assert login(client, "a.rahman", "oldpassword1").status_code == 401
    assert login(client, "a.rahman", "Newer-pass-15").status_code == 200
    assert login(client, "s.iqbal", "keepme-123").status_code == 200
    assert login(client, "m.tariq", seed.SEED_PASSWORD).status_code == 200  # not in the file


def test_set_passwords_from_a_file_refuses_short_passwords_and_a_bad_call(site, tmp_path,
                                                                           settings):
    settings.REPO_ROOT = tmp_path / "repo"
    f = tmp_path / "pw.txt"
    f.write_text("a.rahman coordinator short\nn.hassan it long-enough-1\n")
    with pytest.raises(CommandError, match="under 8 characters for: a.rahman"):
        call_command("set_passwords", "--from", str(f))
    assert M.Account.objects.get(username="n.hassan").password != ""
    f.write_text("just notes\n")
    with pytest.raises(CommandError, match="no line of the form"):
        call_command("set_passwords", "--from", str(f))
    with pytest.raises(CommandError, match="exactly one"):
        call_command("set_passwords", "--from", str(f), "--out", str(tmp_path / "o.txt"))
    settings.REPO_ROOT = tmp_path
    with pytest.raises(CommandError, match="inside the repository"):
        call_command("set_passwords", "--from", str(f))


def test_check_production_lists_every_local_setting(site, settings):
    settings.DEBUG, settings.TIER1_API = True, True
    settings.SECRET_KEY = "dev-only-insecure-key"
    settings.CORS_ALLOWED_ORIGINS, settings.CORS_ALLOWED_ORIGIN_REGEXES = ["http://x"], []
    found = " ".join(problems())
    for word in ("DJANGO_DEBUG", "SECRET_KEY", "TIER1_API", "https origin", "a.rahman"):
        assert word in found
    with pytest.raises(CommandError):
        call_command("check_production")


def test_check_production_passes_when_set_up(site, settings, tmp_path):
    settings.REPO_ROOT = tmp_path / "repo"
    call_command("set_passwords", "--out", str(tmp_path / "pw.txt"))
    settings.DEBUG, settings.TIER1_API = False, False
    settings.SECRET_KEY = "k" * 50
    settings.CORS_ALLOWED_ORIGINS = ["https://sentinel.example.app"]
    assert problems() == []


def test_the_tier1_api_is_not_mounted_when_switched_off(client, site):
    import config.urls

    try:
        with override_settings(TIER1_API=False):
            importlib.reload(config.urls)
            clear_url_caches()
            assert client.get("/api/v1/clips").status_code == 404
            assert client.post("/api/v1/streams").status_code == 404
            assert client.get("/api/v1/health").status_code == 200
    finally:
        importlib.reload(config.urls)
        clear_url_caches()
    assert client.get("/api/v1/clips").status_code == 200
