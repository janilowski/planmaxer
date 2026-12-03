from typing import TypeVar, cast

from chatgpt_plan_auth.const import RESOURCE
from openai import OpenAI, omit
from pydantic import BaseModel

_T = TypeVar("_T", bound=str | BaseModel)


def _client(access_token: str) -> OpenAI:
    if not access_token:
        raise RuntimeError("Brak tokenu dostępu tej aplikacji.")

    # Explicit credentials also override Authorization in OPENAI_CUSTOM_HEADERS.
    return OpenAI(
        api_key=access_token,
        base_url=RESOURCE,
        default_headers={"Authorization": f"Bearer {access_token}"},
        max_retries=0,
    )


def list_models(access_token: str) -> dict[str, str]:
    with _client(access_token) as client:
        # The plan catalog has a models array and preserves the account's ordering.
        try:
            catalog = client.models.with_raw_response.list().http_response.json()
            models = catalog["models"]
            if not isinstance(models, list):
                raise TypeError
            visible = {}
            for model in models:
                if not isinstance(model, dict) or model.get("visibility") != "list":
                    continue
                slug, name = model["slug"], model["display_name"]
                if (
                    not isinstance(slug, str)
                    or not slug
                    or not isinstance(name, str)
                    or not name
                ):
                    raise ValueError
                visible[slug] = name
            return visible
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError("OpenAI zwróciło nieprawidłowy katalog modeli.") from exc


def respond(access_token: str, model: str, prompt: str, result_type: type[_T]) -> _T:
    with (
        _client(access_token) as client,
        client.responses.stream(
            model=model,
            input=[{"role": "user", "content": prompt}],
            store=False,
            text_format=omit if result_type is str else result_type,
        ) as stream,
    ):
        for event in stream:
            if event.type == "error":
                raise RuntimeError(
                    f"Błąd Responses API ({event.code}): {event.message}"
                )
            if event.type == "response.failed":
                error = event.response.error
                detail = (
                    f"{error.code}: {error.message}" if error else "brak szczegółów"
                )
                raise RuntimeError(
                    f"Żądanie w ramach planu ChatGPT nie powiodło się ({detail})."
                )
            if event.type == "response.incomplete":
                raise RuntimeError(
                    "ChatGPT zakończył generowanie niepełną odpowiedzią."
                )
            if event.type != "response.completed":
                continue

            # Only final messages carry the answer. A refusal is a distinct content type.
            texts = []
            parsed = None
            for item in event.response.output:
                if item.type != "message" or item.phase not in (None, "final_answer"):
                    continue
                for part in item.content:
                    if part.type == "refusal":
                        raise RuntimeError(
                            f"ChatGPT odmówił odpowiedzi: {part.refusal}"
                        )
                    if part.type == "output_text":
                        texts.append(part.text)
                        if isinstance(part.parsed, result_type):
                            parsed = part.parsed

            if result_type is str and texts:
                return cast(_T, "".join(texts))
            if parsed is not None:
                return parsed
            raise RuntimeError("ChatGPT nie zwrócił odpowiedzi żądanego typu.")

    raise RuntimeError("Przerwano strumień przed response.completed.")
