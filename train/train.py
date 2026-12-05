import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

chislovie_kolonki = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
kategorii = ["neighbourhood_cleansed", "property_type", "room_type"]
OPLATA = "price"


def read_s3_csv(vedro, kluch):
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="ru-central1",
    )
    otvet = s3.get_object(Bucket=vedro, Key=kluch)
    return pd.read_csv(otvet["Body"])


def pochistit(dannie):
    dannie = dannie.copy()
    dannie = dannie[(dannie[OPLATA] >= 10) & (dannie[OPLATA] <= 2000)]
    dannie = dannie.drop_duplicates()
    return dannie.reset_index(drop=True)


def razdelit(dannie, test_size=0.2, random_state=42):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(dannie, groups=dannie["listing_id"]))
    uchimsya = dannie.iloc[train_idx]
    proveryaem = dannie.iloc[test_idx]
    priznaki = chislovie_kolonki + kategorii
    return uchimsya[priznaki], proveryaem[priznaki], uchimsya[OPLATA], proveryaem[OPLATA]


def sobrat_paiplain(learning_rate=0.05, max_iter=400, max_leaf_nodes=31):
    chisla_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    kategorii_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)),
    ])
    podgotovka = ColumnTransformer([
        ("num", chisla_pipe, chislovie_kolonki),
        ("cat", kategorii_pipe, kategorii),
    ])
    bustik = HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        random_state=42,
    )
    return Pipeline([
        ("prep", podgotovka),
        ("model", TransformedTargetRegressor(regressor=bustik, func=np.log1p, inverse_func=np.expm1)),
    ])


def kak_tam_metriki(nastoyashie_dengi, dengi_kotorie_mi_poluchim):
    return {
        "MAE": mean_absolute_error(nastoyashie_dengi, dengi_kotorie_mi_poluchim),
        "RMSE": mean_squared_error(nastoyashie_dengi, dengi_kotorie_mi_poluchim) ** 0.5,
        "R2": r2_score(nastoyashie_dengi, dengi_kotorie_mi_poluchim),
    }


def main():
    vedro = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    kluch = os.getenv("S3_KEY", "prepared/listings.csv")
    kuda_sohranit = Path(os.getenv("MODEL_PATH", "models/model.pkl"))

    print(f"качаем s3://{vedro}/{kluch}")
    dannie = read_s3_csv(vedro, kluch)
    print("сырые данные:", dannie.shape)

    dannie = pochistit(dannie)
    print("после чистки:", dannie.shape)

    X_train, X_test, y_train, y_test = razdelit(dannie)
    print("train:", X_train.shape, "test:", X_test.shape)

    paiplain = sobrat_paiplain()
    paiplain.fit(X_train, y_train)

    dengi_kotorie_mi_poluchim = paiplain.predict(X_test)
    metriki = kak_tam_metriki(y_test, dengi_kotorie_mi_poluchim)
    for nazvanie, znachenie in metriki.items():
        print(f"{nazvanie}: {znachenie:.3f}")

    kuda_sohranit.parent.mkdir(parents=True, exist_ok=True)
    with open(kuda_sohranit, "wb") as f:
        pickle.dump(paiplain, f)
    print("модель сохранена в", kuda_sohranit, "можно выдыхать")


if __name__ == "__main__":
    main()
