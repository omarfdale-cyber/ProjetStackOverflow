
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Création de l'application FastAPI
app = FastAPI()

# Chargement du modèle
model = joblib.load("model/model.pkl")

# Définition du schéma d’entrée (avec Pydantic)
class InputData(BaseModel):
    text: str

# Définition de la route /predict
@app.post("/predict")
def predict(data: InputData):
    text = data.text
    prediction = model.predict([text])[0]
    return {"tags": prediction}
