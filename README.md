# ntpd-lab02
Brak pytań, na które należało odpowiedzieć.
- train.py - skrypt ładujący dane, definiujący siatkę hiperparametrów (`n_estimators`) i trenujący różne wersje modelu. Automatycznie loguje wyniki do MLflow
- predict.py - skrypt pobierający najlepszy zarejestrowany model z MLflow (po jego `Run ID`) i wykonujący testową predykcję na próbce danych
