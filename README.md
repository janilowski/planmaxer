# planmaxer

`ask()` pozwala lokalnej aplikacji open source wysłać tekst do modelu w ramach planu ChatGPT użytkownika. Wymaga Pythona 3.11+, systemowej przeglądarki i odblokowanego magazynu sekretów (Pęk kluczy w macOS, Secret Service lub KWallet w Linuksie).

Zainstaluj pakiet z katalogu projektu.

```sh
python -m pip install .
```

### Model Pydantic

```python
from pydantic import BaseModel
from planmaxer import ask


class Summary(BaseModel):
    streszczenie: str


answer = ask("Moja aplikacja", "Podsumuj ten tekst: Otwarto nową bibliotekę.", Summary)
print(answer.streszczenie)
```

### Zwykły tekst

```python
from planmaxer import ask

answer = ask("Moja aplikacja", "Jak jest po angielsku „biblioteka”?", str)
print(answer)
```

Przy pierwszym wywołaniu użytkownik zatwierdza w przeglądarce dostęp dla nazwanej aplikacji, a w terminalu wybiera model ze swojego konta. Kolejne wywołania wznawiają sesję i używają zapamiętanego modelu, dopóki jest dostępny. Dla innego konta lub obszaru roboczego podaj osobną etykietę, np. `ask("Moja aplikacja", prompt, str, profile="praca")`.

Podawaj stałą, unikalną nazwę swojej aplikacji. Nazwa wskazuje jej lokalne wpisy w magazynie sekretów. Każda rejestracja wiąże wydany przez OpenAI identyfikator klienta ze zweryfikowaną tożsamością konta. Użytkownik może zarządzać zgodą i limitami w [ustawieniach ChatGPT](https://chatgpt.com/settings/usage).

Odmowa dostępu lub przerwanie strumienia powoduje wyjątek. Pakiet używa wyłącznie tokenu OAuth aplikacji. Wynik typu Pydantic wymaga modelu obsługującego Structured Outputs i zgodnego schematu. [Dokumentacja integracji OpenAI](https://developers.openai.com/siwc/token-sharing-open-source/)

### Testy offline

```sh
python -m pip install '.[test]'
python -m pytest
```
