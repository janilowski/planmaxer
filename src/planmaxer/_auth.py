"""OAuth for one local app installation and one ChatGPT registration."""

import secrets
import time
import webbrowser
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx
import jwt
from chatgpt_plan_auth import (
    DYNAMIC_AGENT_CLIENT,
    PLAN_SCOPE,
    RESOURCE,
    TOKEN_URL,
    AuthorizationRequest,
    ChatGPTCredentials,
    create_authorization_request,
    credentials_from_token,
)
from chatgpt_plan_auth.const import FATAL_REFRESH_ERRORS, HTTP_TIMEOUT, ISSUER
from pydantic import BaseModel, Field, ValidationError

_JWKS = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json", timeout=HTTP_TIMEOUT)
_LOGIN_TIMEOUT = 300
_EXPIRED_REFRESH_ERRORS = FATAL_REFRESH_ERRORS - {"invalid_client"}


class _Grant(str, Enum):
    CODE = "authorization_code"
    REFRESH = "refresh_token"


class _InvalidCode(RuntimeError):
    """Start a new PKCE flow with the registration already issued."""


class RefreshExpired(RuntimeError):
    """The saved grant can no longer be renewed."""


class _TokenResponse(BaseModel):
    # Hide token values even when the provider sends a malformed response.
    access_token: str = Field(min_length=1, repr=False)
    refresh_token: str | None = Field(default=None, min_length=1, repr=False)
    id_token: str | None = Field(default=None, min_length=1, repr=False)
    expires_in: int = Field(gt=0)
    scope: str = ""
    token_type: str
    earliest_refresh_at: str | None = None


def _browser_callback(request: AuthorizationRequest) -> dict[str, str]:
    callback = urlsplit(request.redirect_uri)
    result: dict[str, str] | None = None

    class Handler(BaseHTTPRequestHandler):
        timeout = HTTP_TIMEOUT

        def do_GET(self):
            nonlocal result
            target = urlsplit(self.path)
            if self.headers.get("Host") != address or target.path != callback.path:
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            pairs = parse_qsl(target.query, keep_blank_values=True)
            params = dict(pairs)
            if len(params) != len(pairs) or params.get("state") != request.state:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid OAuth callback")
                return

            result = params
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write("Wróć do aplikacji, aby dokończyć logowanie.".encode())

        def log_message(self, format, *args):
            pass  # The request line contains a one-time authorization code.

    # Bind before opening the browser. Only the port may vary between sign-ins.
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        address = f"127.0.0.1:{server.server_port}"
        request.redirect_uri = callback._replace(netloc=address).geturl()
        authorize = urlsplit(request.url)
        query = dict(parse_qsl(authorize.query))
        query["redirect_uri"] = request.redirect_uri
        if not webbrowser.open(authorize._replace(query=urlencode(query)).geturl()):
            raise RuntimeError(
                "Nie udało się otworzyć przeglądarki do logowania ChatGPT."
            )

        deadline = time.monotonic() + _LOGIN_TIMEOUT
        while result is None:
            server.timeout = deadline - time.monotonic()
            if server.timeout <= 0:
                raise RuntimeError("Upłynął czas oczekiwania na zgodę w przeglądarce.")
            server.handle_request()
    return result


def _token_request(data: dict[str, str]) -> _TokenResponse:
    response = httpx.post(
        TOKEN_URL, data={**data, "resource": RESOURCE}, timeout=HTTP_TIMEOUT
    )
    if response.status_code != HTTPStatus.OK:
        try:
            body = response.json()
        except ValueError:
            body = {}
        error = body.get("error", body) if isinstance(body, dict) else None
        code = error.get("code") if isinstance(error, dict) else error
        if not isinstance(code, str):
            code = "unknown_error"
        if data["grant_type"] == _Grant.CODE and code == "invalid_grant":
            raise _InvalidCode("OpenAI odrzuciło kod autoryzacji (invalid_grant).")
        if data["grant_type"] == _Grant.REFRESH and code in _EXPIRED_REFRESH_ERRORS:
            raise RefreshExpired(
                f"Sesja ChatGPT wygasła lub została cofnięta ({code})."
            )
        raise RuntimeError(
            f"Błąd autoryzacji ChatGPT (HTTP {response.status_code}, {code})."
        )

    try:
        token = _TokenResponse.model_validate_json(response.content)
        if token.token_type.lower() == "bearer":
            return token
    except ValidationError:
        pass
    if data["grant_type"] == _Grant.REFRESH:
        raise RefreshExpired("OpenAI nie zwróciło prawidłowej odświeżonej sesji.")
    raise RuntimeError("OpenAI zwróciło nieprawidłowe dane sesji OAuth.")


def _identity(
    id_token: str, client_id: str, nonce: str, grant: _Grant = _Grant.CODE
) -> dict:
    try:
        header = jwt.get_unverified_header(id_token)
        if header.get("alg") != "RS256" or not header.get("kid"):
            raise jwt.InvalidTokenError()
        key = _JWKS.get_signing_key_from_jwt(id_token)
        claims = jwt.decode(
            id_token,
            key.key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=client_id,
            options={"require": ["iss", "aud", "exp", "iat", "sub"]},
        )
        if claims["aud"] not in (client_id, [client_id]):
            raise jwt.InvalidTokenError()
        if not claims["sub"].strip() or claims.get("azp", client_id) != client_id:
            raise jwt.InvalidTokenError()
        if grant == _Grant.CODE or "nonce" in claims:
            actual = claims.get("nonce")
            if not isinstance(actual, str) or not secrets.compare_digest(
                actual.encode(), nonce.encode()
            ):
                raise jwt.InvalidTokenError()
        return claims
    except jwt.PyJWTError as exc:
        raise RuntimeError(
            "Nie udało się potwierdzić tożsamości ChatGPT przez JWKS."
        ) from exc


def _authorization_code(request: AuthorizationRequest) -> tuple[str, str]:
    params = _browser_callback(request)
    if params.get("state") != request.state:
        raise RuntimeError("Stan logowania ChatGPT jest niezgodny.")
    if "error" in params:
        raise RuntimeError(
            "Logowanie przerwane lub brak zgody na użycie planu ChatGPT."
        )
    issued = params.get("client_id", request.client_id)
    if (
        not issued
        or issued == DYNAMIC_AGENT_CLIENT
        or (not request.registration and issued != request.client_id)
    ):
        raise RuntimeError("Nieprawidłowy identyfikator rejestracji aplikacji ChatGPT.")
    if not params.get("code"):
        raise RuntimeError("Brak kodu autoryzacji ChatGPT.")
    return issued, params["code"]


def login(
    app_name: str,
    host_id: str,
    client_id: str | None = None,
    subject: str | None = None,
    id_token_hint: str | None = None,
    *,
    consent: Literal["default", "request"] = "default",
) -> ChatGPTCredentials:
    for attempt in range(2):
        request = create_authorization_request(
            client_id=client_id,
            ext_agent_host_id=host_id,
            agent_name_hint=app_name,
            id_token_hint=id_token_hint,
        )
        if consent == "request":
            request.url += "&prompt=consent"
        issued, code = _authorization_code(request)
        try:
            token = _token_request(
                {
                    "grant_type": _Grant.CODE.value,
                    "client_id": issued,
                    "code": code,
                    "code_verifier": request.code_verifier,
                    "redirect_uri": request.redirect_uri,
                }
            )
            break
        except _InvalidCode:
            if attempt:
                raise
            # A spent code needs fresh PKCE. The issued registration remains valid.
            client_id = issued

    if not token.id_token:
        raise RuntimeError("Brak tokenu tożsamości ChatGPT.")
    claims = _identity(token.id_token, issued, request.nonce)
    if subject is not None and claims["sub"] != subject:
        raise RuntimeError("Zalogowano inne konto ChatGPT.")
    if PLAN_SCOPE in token.scope.split() and not token.refresh_token:
        raise RuntimeError("OpenAI nie udzieliło dostępu do odświeżania sesji.")

    return credentials_from_token(
        token.model_dump(),
        client_id=issued,
        ext_agent_host_id=host_id,
        sub=claims["sub"],
        email=claims.get("email"),
    )


def refresh(credentials: ChatGPTCredentials) -> ChatGPTCredentials:
    token = _token_request(
        {
            "grant_type": _Grant.REFRESH.value,
            "client_id": credentials.client_id,
            "refresh_token": credentials.refresh_token,
        }
    )
    if not token.refresh_token:
        raise RefreshExpired("OpenAI nie zwróciło nowego tokenu odświeżania sesji.")

    if token.id_token:
        # The keyring retains the ID token verified at login, including its original nonce.
        original = jwt.decode(credentials.id_token, options={"verify_signature": False})
        try:
            claims = _identity(
                token.id_token, credentials.client_id, original["nonce"], _Grant.REFRESH
            )
        except RuntimeError as exc:
            # The exchange consumed the old refresh token.
            raise RefreshExpired("Odświeżona sesja nie przeszła weryfikacji.") from exc
        if claims["sub"] != credentials.sub or claims["aud"] != original["aud"]:
            raise RefreshExpired("Odświeżona sesja należy do innego konta ChatGPT.")

    renewed = credentials_from_token(
        token.model_dump(exclude={"id_token"}),
        client_id=credentials.client_id,
        ext_agent_host_id=credentials.ext_agent_host_id,
        previous=credentials,
    )
    # OAuth permits omission for an unchanged grant. Explicit empty scope revokes access.
    if "scope" in token.model_fields_set:
        renewed.scopes = token.scope.split()
    return renewed
