import os
import pickle
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

PUT_K_MODELKE = os.getenv("MODEL_PATH", "models/model.pkl")
modelka = None


class Hata(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: Optional[float] = None
    bedrooms: Optional[float] = None
    beds: Optional[float] = None
    minimum_nights: Optional[float] = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


def zagruzit_modelku(put=PUT_K_MODELKE):
    with open(put, "rb") as f:
        return pickle.load(f)


@asynccontextmanager
async def lifespan(app):
    global modelka
    modelka = zagruzit_modelku()
    print("модель загружена из", PUT_K_MODELKE)
    yield


app = FastAPI(title="Airbnb price API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": modelka is not None}


@app.post("/predict")
def predict(hata: Hata):
    if modelka is None:
        raise HTTPException(status_code=503, detail="model is not loaded")
    tablichka = pd.DataFrame([hata.model_dump()])
    oplata = modelka.predict(tablichka)[0]
    return {"price": round(float(oplata), 2)}
