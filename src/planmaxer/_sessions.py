"""Store each app's registrations in the OS keyring and serialize token rotation."""

import hashlib
from datetime import UTC, datetime

import keyring
from chatgpt_plan_auth import PLAN_SCOPE, ChatGPTCredentials, create_ext_agent_host_id
from chatgpt_plan_auth.const import TOKEN_EXPIRY_MARGIN
from filelock import FileLock
from keyring.backend import KeyringBackend
from keyring.backends.chainer import ChainerBackend
from keyring.errors import KeyringError
from platformdirs import user_state_path
from pydantic import BaseModel, TypeAdapter, ValidationError

from . import _api, _auth

_NATIVE_KEYRINGS = {
    "keyring.backends.macOS",
    "keyring.backends.SecretService",
    "keyring.backends.libsecret",
    "keyring.backends.kwallet",
}
_HOST_KEY = "host"
_IDENTITY = TypeAdapter(tuple[str, str])


class _Account(BaseModel):
    credentials: ChatGPTCredentials | None = None
    model: str | None = None


def _key(prefix: str, value: str) -> str:
    # Keyring implementations differ in case handling and maximum label length.
    return f"{prefix}.{hashlib.sha256(value.encode()).hexdigest()}"


def _system_keyring() -> KeyringBackend:
    configured = keyring.get_keyring()
    backends = (
        configured.backends if isinstance(configured, ChainerBackend) else [configured]
    )
    for backend in backends:
        if type(backend).__module__ in _NATIVE_KEYRINGS:
            return backend

    raise RuntimeError("Wymagany jest systemowy magazyn sekretów macOS lub Linux.")


def _save(store: KeyringBackend, service: str, key: str, value: str) -> None:
    # KWallet's backend can return normally after a failed write.
    store.set_password(service, key, value)
    if store.get_password(service, key) != value:
        raise KeyringError("Credential write was not confirmed")


def _choose_model(models: dict[str, str], app: str, account: str) -> str:
    if not models:
        raise RuntimeError("OpenAI nie udostępnia modeli dla tego konta i aplikacji.")

    print(f"{app} — modele ChatGPT dla konta {account}")
    choices = list(models)
    for index, name in enumerate(models.values(), start=1):
        print(f"{index}. {name}")
    try:
        index = int(input("Wybierz numer modelu: "))
    except (ValueError, EOFError):
        raise RuntimeError("Wybór modelu wymaga podania numeru z listy.") from None
    if not 1 <= index <= len(choices):
        raise RuntimeError("Podany numer modelu jest poza listą.")
    return choices[index - 1]


def get_session(app_name: str, profile: str = "default") -> tuple[str, str]:
    service = _key("planmaxer", app_name)
    lock_dir = user_state_path("planmaxer")
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Lock before reading, even on a cache hit. No process may reuse a rotated token.
    with FileLock(lock_dir / f"{service}.lock"):
        try:
            return _prepare_session(_system_keyring(), service, app_name, profile)
        except KeyringError:
            raise RuntimeError(
                "Nie można odczytać lub zapisać sesji w magazynie sekretów."
            ) from None


def _prepare_session(
    store: KeyringBackend, service: str, app_name: str, profile: str
) -> tuple[str, str]:
    host_id = store.get_password(service, _HOST_KEY)
    if host_id is None:
        host_id = create_ext_agent_host_id()
        _save(store, service, _HOST_KEY, host_id)

    profile_key = _key("profile", profile)
    registration = store.get_password(service, profile_key)
    client_id = subject = None
    account = _Account()
    if registration is not None:
        account_key = _key("account", registration)
        try:
            client_id, subject = _IDENTITY.validate_json(registration)
            saved = store.get_password(service, account_key)
            if saved is not None:
                account = _Account.model_validate_json(saved)
        except ValidationError:
            raise RuntimeError(
                "Zapisana rejestracja ChatGPT jest uszkodzona."
            ) from None

    credentials = account.credentials
    if credentials is not None and (
        credentials.ext_agent_host_id,
        credentials.client_id,
        credentials.sub,
    ) != (host_id, client_id, subject):
        raise RuntimeError("Zapisana sesja nie należy do tej rejestracji aplikacji.")

    if credentials is None or PLAN_SCOPE not in credentials.scopes:
        if credentials is None:
            credentials = _auth.login(app_name, host_id, client_id, subject)
        else:
            try:
                reply = input(
                    f"{app_name}: udzielić zgody na użycie planu ChatGPT? [t/N] "
                )
            except EOFError:
                reply = ""
            if reply.strip().lower() != "t":
                raise RuntimeError(
                    "Brak zgody na użycie planu ChatGPT przez tę aplikację."
                )
            credentials = _auth.login(
                app_name,
                host_id,
                client_id,
                subject,
                credentials.id_token,
                consent="request",
            )
        identity = (credentials.client_id, credentials.sub)
        if registration is not None and identity != (client_id, subject):
            raise RuntimeError("Zalogowano inne konto lub inną rejestrację ChatGPT.")
        current = _IDENTITY.dump_json(identity).decode()
        account_key = _key("account", current)
        account.credentials = credentials
        _save(store, service, account_key, account.model_dump_json())
        if registration is None:
            _save(store, service, profile_key, current)
    else:
        now = datetime.now(UTC)
        refresh_at = credentials.expires_at - TOKEN_EXPIRY_MARGIN
        if credentials.earliest_refresh_at is not None:
            refresh_at = max(refresh_at, credentials.earliest_refresh_at)
        if now >= refresh_at:
            try:
                credentials = _auth.refresh(credentials)
            except _auth.RefreshExpired:
                account.credentials = None
                _save(store, service, account_key, account.model_dump_json())
                raise
            account.credentials = credentials
            # Commit the whole rotated set before a model request or prompt can fail.
            _save(store, service, account_key, account.model_dump_json())
        elif now >= credentials.expires_at:
            raise RuntimeError(
                "Sesja ChatGPT wygasła i nie można jej jeszcze odświeżyć."
            )

    if PLAN_SCOPE not in credentials.scopes:
        raise RuntimeError("Brak zgody na użycie planu ChatGPT przez tę aplikację.")

    models = _api.list_models(credentials.access_token)
    if account.model is None or account.model not in models:
        account.model = _choose_model(
            models, app_name, credentials.email or credentials.sub
        )
        _save(store, service, account_key, account.model_dump_json())
    return credentials.access_token, account.model
