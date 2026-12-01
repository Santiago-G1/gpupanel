"""The HTTP layer: routing, credentials and cookies, which the unit tests bypass."""

from starlette.testclient import TestClient


def test_the_api_needs_a_credential(panel):
    assert TestClient(panel.app).get("/api/status").status_code == 401


def test_a_bad_login_is_a_401(panel, monkeypatch):
    monkeypatch.setattr(panel, "LOGIN_DELAY", 0)
    r = TestClient(panel.app).post("/api/login", json={"user": "x", "password": "y"})
    assert r.status_code == 401


def test_a_good_login_sets_an_http_only_cookie(panel):
    r = TestClient(panel.app).post(
        "/api/login", json={"user": panel.PANEL_USER, "password": panel.PANEL_PASSWORD})
    assert r.status_code == 200
    cookie = r.headers.get("set-cookie", "").lower()
    assert "httponly" in cookie and "samesite=lax" in cookie


def test_the_dashboard_redirects_to_login(panel):
    r = TestClient(panel.app).get("/", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"].endswith("/login")


def test_a_session_probe_is_not_cached(panel):
    r = TestClient(panel.app).get("/api/session")
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-store"


def test_an_unknown_api_route_is_not_cached(panel):
    r = TestClient(panel.app).get("/api/nope")
    assert r.status_code == 404
    assert r.headers.get("cache-control") == "no-store"
