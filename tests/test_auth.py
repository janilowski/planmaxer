import base64
import hashlib
import socket
import time
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt
import pytest
from chatgpt_plan_auth import DYNAMIC_AGENT_CLIENT, PLAN_SCOPE, RESOURCE, TOKEN_URL
from chatgpt_plan_auth.const import ISSUER
from cryptography.hazmat.primitives.asymmetric import rsa

from planmaxer import _auth


@pytest.fixture(scope="module")
def key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def jwks(monkeypatch, key):
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    monkeypatch.setattr(
        _auth._JWKS, "fetch_data", lambda: {"keys": [{**jwk, "kid": "test-key"}]}
    )


def sign(key, **overrides):
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "sub": "alice",
        "aud": "issued-client",
        "iat": now,
        "exp": now + 3600,
        "nonce": "nonce",
    }
    return jwt.encode(
        {**claims, **overrides}, key, algorithm="RS256", headers={"kid": "test-key"}
    )


def test_browser_login_and_rotation(monkeypatch, key, jwks):
    # Deliver the browser callback over a socket pair without binding a network port.
    requests = []
    authorize = {}

    class BrowserServer(_auth.HTTPServer):
        def server_bind(self):
            assert self.server_address == ("127.0.0.1", 0)
            self.server_port = 42000

        def server_activate(self):
            pass

        def handle_request(self):
            state = "unrelated" if not requests else authorize["state"]
            query = urlencode(
                {"code": "approved", "state": state, "client_id": "issued-client"}
            )
            client, server = socket.socketpair()
            with client, server:
                client.sendall(
                    f"GET /auth/callback?{query} HTTP/1.0\r\nHost: 127.0.0.1:42000\r\n\r\n".encode()
                )
                self.finish_request(server, ("127.0.0.1", 1234))
                requests.append(client.recv(4096))

    def open_browser(url):
        authorize.update((k, v[0]) for k, v in parse_qs(urlsplit(url).query).items())
        assert authorize["client_id"] == DYNAMIC_AGENT_CLIENT
        assert authorize["agent_name_hint"] == "My app"
        assert authorize["ext_agent_host_id"] == "host"
        assert PLAN_SCOPE in authorize["scope"].split()
        assert authorize["code_challenge_method"] == "S256"
        assert authorize["redirect_uri"] == "http://127.0.0.1:42000/auth/callback"
        return True

    def exchange(url, *, data, timeout):
        assert url == TOKEN_URL
        assert data["client_id"] == "issued-client"
        assert data["resource"] == RESOURCE
        body = {
            "access_token": "access",
            "refresh_token": "refresh",
            "token_type": "Bearer",
            "expires_in": 3600,
        }
        if data["grant_type"] == "authorization_code":
            challenge = hashlib.sha256(data["code_verifier"].encode()).digest()
            assert (
                base64.urlsafe_b64encode(challenge).decode().rstrip("=")
                == authorize["code_challenge"]
            )
            assert data["redirect_uri"] == authorize["redirect_uri"]
            assert data["code"] == "approved"
            body.update(id_token=sign(key, nonce=authorize["nonce"]), scope=PLAN_SCOPE)
        else:
            assert data["grant_type"] == "refresh_token"
            assert data["refresh_token"] == "refresh"
            assert "scope" not in data
            body.update(access_token="renewed", refresh_token="replacement")
        return httpx.Response(200, json=body)

    monkeypatch.setattr(_auth, "HTTPServer", BrowserServer)
    monkeypatch.setattr(_auth.webbrowser, "open", open_browser)
    monkeypatch.setattr(_auth.httpx, "post", exchange)

    credentials = _auth.login("My app", "host")
    assert b"400" in requests[0] and b"200" in requests[1]
    assert b"Return to the app to finish signing in." in requests[1]
    assert credentials.sub == "alice"
    assert credentials.scopes == [PLAN_SCOPE]
    renewed = _auth.refresh(credentials)
    assert (renewed.access_token, renewed.refresh_token, renewed.scopes) == (
        "renewed",
        "replacement",
        [PLAN_SCOPE],
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"iss": "wrong"},
        {"aud": "wrong"},
        {"aud": ["issued-client", "another-client"]},
        {"exp": 1},
        {"nonce": "wrong"},
        {"sub": ""},
    ],
)
def test_reject_invalid_identity(key, jwks, changes):
    with pytest.raises(RuntimeError, match="JWKS"):
        _auth._identity(sign(key, **changes), "issued-client", "nonce")


def test_reject_wrong_signature(jwks):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with pytest.raises(RuntimeError, match="JWKS"):
        _auth._identity(sign(other), "issued-client", "nonce")


@pytest.mark.parametrize(
    ("params", "stored_client", "error"),
    [
        ({"error": "access_denied"}, None, "permission"),
        ({"error": "access_denied", "state": ""}, None, "state"),
        ({"code": "code"}, None, "registration"),
        ({"code": "code", "client_id": DYNAMIC_AGENT_CLIENT}, None, "registration"),
        ({"code": "code", "client_id": "different"}, "issued-client", "registration"),
    ],
)
def test_stop_before_exchange(monkeypatch, params, stored_client, error):
    monkeypatch.setattr(
        _auth, "_browser_callback", lambda request: {"state": request.state, **params}
    )
    monkeypatch.setattr(
        _auth.httpx, "post", lambda *a, **k: pytest.fail("unexpected exchange")
    )
    with pytest.raises(RuntimeError, match=error):
        _auth.login("A", "host", stored_client)


def test_terminal_refresh_error(monkeypatch):
    def expired(*args, **kwargs):
        return httpx.Response(400, json={"error": {"code": "refresh_token_reused"}})

    monkeypatch.setattr(_auth.httpx, "post", expired)
    with pytest.raises(_auth.RefreshExpired, match="refresh_token_reused"):
        _auth._token_request({"grant_type": "refresh_token"})


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({}, None),
        ({"sub": "someone-else"}, "different ChatGPT account"),
        ({"nonce": "wrong"}, "verification"),
    ],
)
def test_refresh_validates_replacement_identity(
    monkeypatch, key, jwks, overrides, error
):
    from chatgpt_plan_auth import credentials_from_token

    active = credentials_from_token(
        {
            "access_token": "old-access",
            "refresh_token": "old-refresh",
            "id_token": sign(key),
            "scope": PLAN_SCOPE,
        },
        client_id="issued-client",
        ext_agent_host_id="host",
        sub="alice",
    )
    response = _auth._TokenResponse(
        access_token="renewed",
        refresh_token="replacement",
        expires_in=3600,
        token_type="Bearer",
        id_token=sign(key, **overrides),
        scope="",
    )
    monkeypatch.setattr(_auth, "_token_request", lambda data: response)
    if error:
        with pytest.raises(_auth.RefreshExpired, match=error):
            _auth.refresh(active)
    else:
        assert _auth.refresh(active).scopes == []


@pytest.mark.parametrize("second_status", [200, 400])
def test_retry_code_exchange_with_same_registration(
    monkeypatch, jwks, key, second_status
):
    attempts = []

    def authorize(request):
        attempts.append(request)
        callback = {"state": request.state, "code": str(len(attempts))}
        if len(attempts) == 1:
            callback["client_id"] = "issued-client"
        return callback

    def exchange(url, *, data, timeout):
        assert data["client_id"] == "issued-client"
        if len(attempts) == 1 or second_status == 400:
            return httpx.Response(400, json={"error": "invalid_grant"})
        return httpx.Response(
            200,
            json={
                "access_token": "access",
                "refresh_token": "refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": PLAN_SCOPE,
                "id_token": sign(key, nonce=attempts[-1].nonce),
            },
        )

    monkeypatch.setattr(_auth, "_browser_callback", authorize)
    monkeypatch.setattr(_auth.httpx, "post", exchange)
    if second_status == 200:
        assert _auth.login("A", "host").sub == "alice"
    else:
        with pytest.raises(RuntimeError, match="invalid_grant"):
            _auth.login("A", "host")
    first, second = attempts
    assert (first.client_id, second.client_id) == (
        DYNAMIC_AGENT_CLIENT,
        "issued-client",
    )
    assert first.state != second.state and first.nonce != second.nonce
    assert first.code_verifier != second.code_verifier
