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
        raise ValueError("Enter the app name to display during sign-in.")
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("Enter a profile name.")
    if not isinstance(prompt, str):
        raise TypeError("The prompt must be a string.")
    if result_type is not str and (
        not isinstance(result_type, type) or not issubclass(result_type, BaseModel)
    ):
        raise TypeError("The response type must be str or a Pydantic model class.")

    try:
        token, model = _sessions.get_session(app_name, profile)
        return _api.respond(token, model, prompt, result_type)
    except (AuthenticationError, PermissionDeniedError) as exc:
        detail = (
            subscription_error_message(exc)
            or "Check the app's permissions in ChatGPT settings."
        )
        raise PermissionError(
            f"ChatGPT denied access to {app_name!r}. {detail}"
        ) from exc
