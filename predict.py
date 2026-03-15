import mlflow.sklearn
from sklearn.datasets import load_breast_cancer

RUN_ID = "98585e477662484e93b5c21322cfa8f1" 
model_uri = f"runs:/{RUN_ID}/model"

# ładowanie modelu
loaded_model = mlflow.sklearn.load_model(model_uri)

data = load_breast_cancer()
sample_X = data.data[0:1] 
real_label = data.target[0]
class_name = data.target_names[real_label]

# predykcja
pred = loaded_model.predict(sample_X) 
predicted_class_name = data.target_names[pred[0]]


print(f"Przewidziana klasa: {pred[0]} ({predicted_class_name})")
print(f"Rzeczywista klasa: {real_label} ({class_name})")

if pred[0] == real_label:
    print("Model przewidział poprawnie")