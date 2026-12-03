import json
import multiprocessing
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, call, patch

import pytest
from chatgpt_plan_auth import PLAN_SCOPE, ChatGPTCredentials

from planmaxer import _sessions, ask


class FakeKeyring:
    """Share synthetic keyring records between offline test processes."""

    def __init__(self, path):
        self.path = path

    def get_password(self, service, key):
        record = self.path / service / key
        return record.read_text() if record.exists() else None

    def set_password(self, service, key, value):
        directory = self.path / service
        directory.mkdir(parents=True, exist_ok=True)
        (directory / key).write_text(value)


def sign_in(app, host_id, client_id=None, subject=None):
    return ChatGPTCredentials(
        client_id=client_id or f"id-{app}",
        ext_agent_host_id=host_id,
        sub=subject or "same-subject",
        email="example@test.invalid",
        access_token=f"access-{app}",
        refresh_token="refresh",
        id_token="id-token",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        scopes=[PLAN_SCOPE],
    )


@pytest.fixture
def local(tmp_path, monkeypatch):
    store = FakeKeyring(tmp_path / "keyring")
    monkeypatch.setattr(_sessions, "_system_keyring", lambda: store)
    monkeypatch.setattr(_sessions, "user_state_path", lambda name: tmp_path / "state")
    monkeypatch.setattr(
        _sessions._api, "list_models", lambda token: {"a": "Alpha", "b": "Beta"}
    )
    monkeypatch.setattr(_sessions._auth, "login", Mock(side_effect=sign_in))
    monkeypatch.setattr("builtins.input", Mock(return_value="2"))
    return store


def test_ask_remembers_app_specific_choice(local, monkeypatch):
    respond = Mock(return_value="result")
    monkeypatch.setattr(_sessions._api, "respond", respond)
    assert ask("App", "first", str) == "result"
    with patch("builtins.input", side_effect=AssertionError):
        assert ask("App", "second", str) == "result"
    assert ask("app", "other", str) == "result"
    assert _sessions._auth.login.call_count == 2
    assert respond.call_args_list == [
        call("access-App", "b", "first", str),
        call("access-App", "b", "second", str),
        call("access-app", "b", "other", str),
    ]


def test_profiles_separate_accounts_with_same_email(local):
    def login(app, host_id, *_):
        index = _sessions._auth.login.call_count
        return replace(
            sign_in(app, host_id),
            client_id=f"client-{index}",
            access_token=f"token-{index}",
        )

    _sessions._auth.login.side_effect = login
    assert _sessions.get_session("App", "Work") == ("token-1", "b")
    assert _sessions.get_session("App", "work") == ("token-2", "b")
    assert _sessions.get_session("App", "Work") == ("token-1", "b")
    calls = _sessions._auth.login.call_args_list
    assert len(calls) == 2
    assert calls[0].args[1] == calls[1].args[1]


def test_removed_model_requires_new_choice(local, monkeypatch):
    _sessions.get_session("App")
    monkeypatch.setattr(_sessions._api, "list_models", lambda token: {"new": "New"})
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    assert _sessions.get_session("App") == ("access-App", "new")


def test_decline_stops_before_discovery_and_reconsent_is_explicit(local, monkeypatch):
    def login(app, host_id, *_):
        return replace(sign_in(app, host_id), scopes=[])

    _sessions._auth.login.side_effect = login
    monkeypatch.setattr(_sessions._api, "list_models", Mock(side_effect=AssertionError))
    with pytest.raises(RuntimeError, match="permission to use your ChatGPT plan"):
        _sessions.get_session("App")

    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    with pytest.raises(RuntimeError, match="permission to use your ChatGPT plan"):
        _sessions.get_session("App")

    first_login = _sessions._auth.login.call_args
    _sessions._auth.login.side_effect = None
    _sessions._auth.login.return_value = sign_in("App", first_login.args[1])
    monkeypatch.setattr("builtins.input", Mock(side_effect=["y", "1"]))
    monkeypatch.setattr(_sessions._api, "list_models", lambda token: {"a": "Alpha"})
    assert _sessions.get_session("App") == ("access-App", "a")
    _sessions._auth.login.assert_called_with(
        "App",
        first_login.args[1],
        "id-App",
        "same-subject",
        "id-token",
        consent="request",
    )


def expire_saved_account(store):
    (path,) = store.path.glob("*/account.*")
    data = json.loads(path.read_text())
    data["credentials"]["expires_at"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(data))
    return path


def test_terminal_refresh_clears_tokens_and_retains_registration(local, monkeypatch):
    _sessions.get_session("App")
    path = expire_saved_account(local)
    monkeypatch.setattr(
        _sessions._auth,
        "refresh",
        Mock(side_effect=_sessions._auth.RefreshExpired("expired")),
    )
    with pytest.raises(_sessions._auth.RefreshExpired):
        _sessions.get_session("App")
    assert json.loads(path.read_text()) == {"credentials": None, "model": "b"}
    assert _sessions.get_session("App") == ("access-App", "b")
    assert _sessions._auth.login.call_args.args[2:] == ("id-App", "same-subject")


def _refresh_worker(tmp_path, ready, result):
    store = FakeKeyring(tmp_path / "keyring")

    def refresh(credentials):
        with (tmp_path / "refreshes").open("a") as calls:
            calls.write(f"{credentials.refresh_token}\n")
        time.sleep(
            0.1
        )  # Keep the first exchange in flight when the second caller starts.
        return replace(
            credentials,
            access_token="renewed",
            refresh_token="replacement",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )

    with (
        patch.object(_sessions, "user_state_path", return_value=tmp_path / "state"),
        patch.object(_sessions, "_system_keyring", return_value=store),
        patch.object(_sessions._auth, "refresh", side_effect=refresh),
        patch.object(_sessions._api, "list_models", return_value={"b": "Beta"}),
    ):
        ready.wait(timeout=10)
        result.put(_sessions.get_session("App"))


def test_two_processes_rotate_once(local, tmp_path):
    _sessions.get_session("App")
    path = expire_saved_account(local)
    ctx = multiprocessing.get_context("spawn")
    ready, result = ctx.Barrier(2), ctx.Queue()
    workers = [
        ctx.Process(target=_refresh_worker, args=(tmp_path, ready, result))
        for _ in range(2)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=20)
        assert worker.exitcode == 0

    assert [result.get(timeout=1) for _ in workers] == [("renewed", "b")] * 2
    assert (tmp_path / "refreshes").read_text().splitlines() == ["refresh"]
    assert json.loads(path.read_text())["credentials"]["refresh_token"] == "replacement"


def test_rejects_non_native_backend(monkeypatch):
    monkeypatch.setattr(_sessions.keyring, "get_keyring", object)
    with pytest.raises(RuntimeError, match="system keyring"):
        _sessions._system_keyring()


def test_recover_missing_account_record_using_issued_client(local):
    _sessions.get_session("App")
    (record,) = local.path.glob("*/account.*")
    record.unlink()  # Simulate interruption between Keychain's delete and add.
    _sessions.get_session("App")
    assert _sessions._auth.login.call_args.args[2:] == ("id-App", "same-subject")


def test_unconfirmed_keyring_write_stops_login(local, monkeypatch):
    monkeypatch.setattr(local, "set_password", lambda service, key, value: None)
    with pytest.raises(RuntimeError, match="system keyring"):
        _sessions.get_session("App")
    _sessions._auth.login.assert_not_called()
