import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from train import train


@pytest.fixture
def haty():
    return pd.DataFrame({
        "latitude": 51.5, "longitude": -0.1, "accommodates": [2, 4] * 30,
        "bathrooms": 1, "bedrooms": [1, np.nan] * 30, "beds": 2,
        "minimum_nights": 3, "neighbourhood_cleansed": "Camden",
        "property_type": "Flat", "room_type": ["Private room", "Entire home/apt"] * 30
    })


@pytest.fixture
def modelka(haty):
    return train.sobrat_paiplain(max_iter=5).fit(haty, [90, 180] * 30)


def test_vedro(monkeypatch):
    s3 = Mock()
    s3.get_object.return_value = {"Body": BytesIO(b"price\n5\n100\n100\n2001\n")}
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=s3))
    for key in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]:
        monkeypatch.setenv(key, "test")
    dannie = train.read_s3_csv("vedro", "haty.csv")
    s3.get_object.assert_called_once_with(Bucket="vedro", Key="haty.csv")
    assert train.pochistit(dannie).price.tolist() == [100]


def test_noviy_raion(haty, modelka):
    novie = haty.head(3).assign(neighbourhood_cleansed="Omsk")
    assert np.isfinite(modelka["prep"].transform(novie)).all()
    ceny = modelka.predict(novie)
    assert len(ceny) == 3
    assert np.isfinite(ceny).all()


def test_sohranenie(tmp_path, haty, modelka):
    put = tmp_path / "model.pkl"
    put.write_bytes(pickle.dumps(modelka))
    kopiya = app.zagruzit_modelku(put)
    np.testing.assert_allclose(kopiya.predict(haty), modelka.predict(haty))


def test_predict(monkeypatch, haty, modelka):
    monkeypatch.setattr(app, "zagruzit_modelku", lambda: modelka)
    monkeypatch.setattr(app, "modelka", None)
    with TestClient(app.app) as klient:
        otvet = klient.post("/predict", json=haty.iloc[0].to_dict())
        assert otvet.status_code == 200
        assert otvet.json()["price"] == round(float(modelka.predict(haty.head(1))[0]), 2)
        assert klient.post("/predict", json={}).status_code == 422
