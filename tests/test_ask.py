from unittest.mock import patch

import httpx2
import pytest
from openai import AuthenticationError, PermissionDeniedError

from planmaxer import _sessions, ask


@pytest.mark.parametrize(
    ("error", "status", "code", "hint"),
    [
        (AuthenticationError, 401, None, "sign in with ChatGPT again"),
        (
            PermissionDeniedError,
            403,
            "subscription_sharing_user_not_eligible",
            "Check your plan",
        ),
        (PermissionDeniedError, 403, None, "Check the app's permissions"),
    ],
)
def test_access_error_in_english(error, status, code, hint):
    response = httpx2.Response(
        status, request=httpx2.Request("GET", "https://example.invalid")
    )
    cause = error("Access denied", response=response, body={"code": code})
    with (
        patch.object(_sessions, "get_session", side_effect=cause),
        pytest.raises(PermissionError, match=hint) as denied,
    ):
        ask("My App", "Question", str)

    assert denied.value.__cause__ is cause
