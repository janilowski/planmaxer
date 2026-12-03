from typing import TypeVar

from chatgpt_plan_auth.requests import subscription_error_message
from openai import AuthenticationError, PermissionDeniedError
from pydantic import BaseModel

from . import _api, _sessions

__all__ = ["ask"]

_T = TypeVar("_T", bound=str | BaseModel)


def ask(
    app_name: str, prompt: str, result_type: type[_T], *, profile: str = "default"
) -> _T:
    """Ask the selected model using this application's ChatGPT authorization."""
    if not isinstance(app_name, str) or not app_name.strip():
        raise ValueError("Podaj nazwę aplikacji wyświetlaną podczas logowania.")
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("Podaj nazwę profilu.")
    if not isinstance(prompt, str):
        raise TypeError("Prompt musi być tekstem.")
    if result_type is not str and (
        not isinstance(result_type, type) or not issubclass(result_type, BaseModel)
    ):
        raise TypeError("Typ odpowiedzi musi być str lub modelem Pydantic.")

    try:
        token, model = _sessions.get_session(app_name, profile)
        return _api.respond(token, model, prompt, result_type)
    except (AuthenticationError, PermissionDeniedError) as exc:
        detail = (
            subscription_error_message(exc)
            or "Sprawdź uprawnienia aplikacji w ChatGPT."
        )
        raise PermissionError(
            f"ChatGPT odmówił dostępu aplikacji {app_name!r}. {detail}"
        ) from exc
