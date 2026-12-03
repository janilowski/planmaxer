# planmaxer

Use a ChatGPT plan from a local, open-source Python app. Call `ask(app_name, prompt, result_type)` with a Pydantic model to get a validated instance, or with `str` to get plain text.

Requires Python 3.11 or later, a system browser, and an unlocked secret store (Keychain on macOS, Secret Service or KWallet on Linux). Install from the project directory:

```sh
python -m pip install .
```

## Pydantic model

```python
from pydantic import BaseModel
from planmaxer import ask


class Summary(BaseModel):
    summary: str


answer = ask("My App", "Summarize this text: The new library opened on Monday.", Summary)
print(answer.summary)
```

Choose a ChatGPT model that supports Structured Outputs and use a compatible schema.

## Plain text

```python
from planmaxer import ask

answer = ask("My App", "Suggest a title for a newsletter about local libraries.", str)
print(answer)
```

## Sign-in and model selection

On the first call, the user authorizes the named app in their browser, then chooses a model from their account in the terminal. Later calls reuse the saved session and model. If the model becomes unavailable, the user chooses another one.

Use a unique, stable app name so the package can find its entries in the system secret store. Each registration binds the client ID issued by OpenAI to a verified account identity. To use another account or workspace, pass a separate profile name, such as `ask("My App", prompt, str, profile="work")`.

Requests use the app's OAuth token. Denied access or an interrupted stream raises an exception. Users can manage permissions and limits in [ChatGPT settings](https://chatgpt.com/settings/usage). See the [OpenAI integration guide](https://developers.openai.com/siwc/token-sharing-open-source/) for protocol details.

## Offline tests

```sh
python -m pip install '.[test]'
python -m pytest
```
