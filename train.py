import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("file:./mlruns")

data = load_breast_cancer()
X = data.data
y = data.target


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

n_estimators_list = [10, 50, 100]

for n_est in n_estimators_list:
    with mlflow.start_run():
        # inicjalizacja
        model = RandomForestClassifier(n_estimators=n_est, random_state=42)
        
        # trenowanie
        model.fit(X_train, y_train)

        # predykcja
        y_pred = model.predict(X_test)

        # obliczanie accuracy
        acc = accuracy_score(y_test, y_pred)

        # logowanie parametrów
        mlflow.log_param("n_estimators", n_est)

        # logowanie metryk
        mlflow.log_metric("accuracy", acc)

        # logowanie modelu
        mlflow.sklearn.log_model(model, name="model")
        
        print(f"Wytrenowano model z n_estimators={n_est}. Dokładność (Accuracy): {acc:.4f}")

print("Uruchom 'mlflow ui' aby sprawdzić wyniki")