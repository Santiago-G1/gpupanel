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


def test_an_oversized_api_body_is_refused_before_it_is_read(panel):
    r = TestClient(panel.app).post(
        "/api/login", content=b"x" * (panel.MAX_API_BODY + 1),
        headers={"content-type": "application/json"})
    assert r.status_code == 413
    assert r.headers.get("x-content-type-options") == "nosniff"


def test_the_page_markup_is_not_served_from_the_static_mount(panel):
    client = TestClient(panel.app)
    # The pages have their own routes, behind the login check.
    assert client.get("/static/index.html").status_code == 404
    assert client.get("/static/howto.html").status_code == 404
    assert client.get("/static/panel.css").status_code == 200


def test_a_cross_origin_logout_is_refused(panel, monkeypatch):
    monkeypatch.setattr(panel, "LOGIN_DELAY", 0)
    client = TestClient(panel.app)
    assert client.post("/api/login", json={
        "user": panel.PANEL_USER, "password": panel.PANEL_PASSWORD}).status_code == 200

    assert client.post("/api/logout", headers={"origin": "http://evil.test"}).status_code == 403
    assert client.post("/api/logout", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert client.post("/api/logout", headers={"origin": "http://testserver"}).status_code == 200


def test_the_correct_password_is_not_locked_out_by_earlier_typos(panel, monkeypatch):
    # Behind a shared proxy every browser has the same address: locking that
    # address out also locked out the operator who then typed it right.
    monkeypatch.setattr(panel, "LOGIN_DELAY", 0)
    client = TestClient(panel.app)
    for _ in range(6):
        client.post("/api/login", json={"user": panel.PANEL_USER, "password": "nope"})

    r = client.post("/api/login", json={"user": panel.PANEL_USER, "password": panel.PANEL_PASSWORD})
    assert r.status_code == 200


def test_hsts_is_only_sent_over_https(panel, monkeypatch):
    client = TestClient(panel.app)
    plain = client.get("/login")
    assert "strict-transport-security" not in plain.headers

    # A header from a peer that is not a configured proxy is not believed.
    spoofed = client.get("/login", headers={"x-forwarded-proto": "https"})
    assert "strict-transport-security" not in spoofed.headers

    monkeypatch.setattr(panel, "TRUSTED_PROXIES", ["testclient"])
    secure = client.get("/login", headers={"x-forwarded-proto": "https"})
    assert secure.headers["strict-transport-security"].startswith("max-age=")
    # The session cookie is Secure on the same condition.
    login = client.post("/api/login", headers={"x-forwarded-proto": "https"},
                        json={"user": panel.PANEL_USER, "password": panel.PANEL_PASSWORD})
    assert "secure" in login.headers["set-cookie"].lower()


def test_a_proxy_secret_proves_the_proxy_from_the_bridge(panel, monkeypatch):
    monkeypatch.setattr(panel, "PROXY_SECRET", "s3cret")
    client = TestClient(panel.app)
    r = client.get("/login", headers={"x-panel-proxy-token": "s3cret",
                                      "x-forwarded-proto": "https"})
    assert r.headers["strict-transport-security"].startswith("max-age=")
    wrong = client.get("/login", headers={"x-panel-proxy-token": "nope",
                                          "x-forwarded-proto": "https"})
    assert "strict-transport-security" not in wrong.headers


def test_a_cross_site_log_get_is_refused(panel, monkeypatch):
    monkeypatch.setattr(panel, "LOGIN_DELAY", 0)
    monkeypatch.setattr(panel, "llama_logs", lambda lines=200: ["line"])
    client = TestClient(panel.app)
    assert client.post("/api/login", json={
        "user": panel.PANEL_USER, "password": panel.PANEL_PASSWORD}).status_code == 200

    cross = client.get("/api/llama/logs", headers={"sec-fetch-site": "cross-site"})
    assert cross.status_code == 403
    same = client.get("/api/llama/logs", headers={"sec-fetch-site": "same-origin"})
    assert same.status_code == 200
    assert same.json()["lines"] == ["line"]


def test_a_font_is_served_as_a_font(panel):
    # The panel sends X-Content-Type-Options: nosniff, so a woff2 answered as
    # text/plain is a font the browser refuses to decode.
    client = TestClient(panel.app)
    font = client.get("/static/fonts/inter-latin-vf.woff2")
    assert font.status_code == 200
    assert font.headers["content-type"] == "font/woff2"
    css = client.get("/static/panel.css")
    assert css.headers["content-type"].startswith("text/css")


def test_the_login_page_font_is_allowed_by_the_policy(panel):
    # login.html is served without a session and carries its display font as a
    # data: URI; default-src alone would block it.
    r = TestClient(panel.app).get("/login")
    policy = r.headers["content-security-policy"]
    assert "font-src 'self' data:" in policy


def test_every_page_has_a_favicon(panel):
    client = TestClient(panel.app)
    assert 'rel="icon"' in client.get("/login").text


def test_the_static_html_guard_survives_a_trailing_slash(panel):
    client = TestClient(panel.app)
    assert client.get("/static/index.html").status_code == 404
    assert client.get("/static/index.html/").status_code == 404
    assert client.get("/static/howto.html/").status_code == 404


def test_metrics_is_not_cached(panel):
    r = TestClient(panel.app).get("/metrics")
    assert r.status_code == 401
    assert r.headers.get("cache-control") == "no-store"
