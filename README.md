# Сколько стоит переночевать в Лондоне

Короче, это проект, где модель угадывает цену квартиры на Airbnb в Лондоне. Спойлер: дорого.

Что тут происходит:
- данные лежат в S3, мы их оттуда тащим
- обучаем модель и сохраняем её в `model.pkl`
- поднимаем API, которому кидаешь квартиру, а он говорит цену
- всё это крутится в двух докер-контейнерах, которые дружат через docker compose

## Данные

Лежат в Яндекс S3:

- endpoint: `https://storage.yandexcloud.net`
- bucket: `mlops26-course-bucket`
- key: `prepared/listings.csv`

Там 20151 объявление и 13 колонок. Предсказываем `price` (цена за ночь в фунтах, больно смотреть).

Что даём модели:
- числа: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`
- категории: `neighbourhood_cleansed`, `property_type`, `room_type`

Пара моментов:
- одна и та же квартира встречается в данных несколько раз (разные даты), поэтому train и test делим по `listing_id`, чтобы модель не списывала
- квартиры дешевле 10 и дороже 2000 фунтов выкинули, это либо ошибка, либо дворец
- учим модель на логарифме цены, потому что цены очень разные и без этого модель грустит

## Что получилось

| модель | MAE | RMSE | R2 |
|---|---:|---:|---:|
| просто медиана (тупой вариант) | 120.2 | 191.9 | -0.05 |
| HistGradientBoosting | 64.5 | 118.2 | 0.60 |

Модель ошибается в среднем на 65 фунтов. Тупая медиана ошибается на 120. Модель победила, медиана плачет.

## Что где лежит

```
.
├── 01_training.ipynb      читаем данные, смотрим на них, обучаем модель руками
├── 02_pipeline.ipynb      то же самое, но красиво через Pipeline, сохраняем model.pkl
├── train/
│   ├── train.py           скрипт, который делает всё обучение сам
│   ├── requirements.txt
│   └── Dockerfile
├── api/
│   ├── app.py             FastAPI, тут живёт /predict
│   ├── requirements.txt
│   └── Dockerfile
├── compose.yaml           запускает train, потом api
├── .env.example           какие переменные нужны (без самих ключей, не надейтесь)
├── .gitignore
└── .dockerignore
```

`model.pkl` в гите нет, он сам появится при запуске.

## Ключи от S3

Ключей в репозитории нет и не будет. Нужны переменные окружения:

| переменная | что это |
|---|---|
| `AWS_ACCESS_KEY_ID` | ID ключа |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ (он секретный) |
| `S3_ENDPOINT_URL` | по умолчанию `https://storage.yandexcloud.net` |
| `S3_BUCKET` | по умолчанию `mlops26-course-bucket` |
| `S3_KEY` | по умолчанию `prepared/listings.csv` |

Для докера копируем `.env.example` в `.env` и вписываем туда ключи:

```bash
cp .env.example .env
```

Для ноутбуков можно положить рядом файл `secretkeys.py` (он в `.gitignore`, так что не утечёт):

```python
KEY_ID = "..."
ACCESS_KEY = "..."
```

## Как запустить ноутбуки

```bash
pip install -r train/requirements.txt matplotlib jupyter
jupyter notebook
```

Открываем `01_training.ipynb`, потом `02_pipeline.ipynb`, жмём ячейки сверху вниз. Второй ноутбук сохранит `models/model.pkl`.

## Как запустить докер

```bash
docker compose up --build
```

Что будет:
1. стартует `train`, качает данные из S3, учит модель, сохраняет `model.pkl` в общий volume и спокойно умирает (с кодом 0, всё ок)
2. только после этого стартует `api`, берёт готовую модель и ждёт запросы на порту 8000

Если надо только обучить:

```bash
docker compose run --rm train
```

## Как спросить цену

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 4,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ:

```json
{"price": 231.37}
```

231 фунт за ночь на двоих в Кенсингтоне. Я бы не поехал.

Для винды (PowerShell):

```powershell
$body = @{latitude=51.5111; longitude=-0.19825; accommodates=2; bathrooms=1.0; bedrooms=1.0; beds=1.0; minimum_nights=4; neighbourhood_cleansed="Kensington and Chelsea"; property_type="Entire rental unit"; room_type="Entire home/apt"} | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $body
```

Ещё можно потыкать API в браузере: http://localhost:8000/docs

## Ветки

Каждая часть делалась в своей ветке и мёржилась в `main` через Pull Request, всё по-честному:

- `feature/training` - README, .gitignore, 01_training.ipynb
- `feature/pipeline` - 02_pipeline.ipynb
- `feature/docker-batch` - train/
- `feature/docker-api` - api/, compose.yaml

## ДЗ2. Сколько листьев нужно Лондону

Из корня проекта в Python 3.12:

```bash
pip install -r train/requirements.txt mlflow-skinny==3.18.2 jupyter
jupyter notebook 03_mlflow.ipynb
```

Перед запуском задай AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY в окружении. Настройки S3 те же, что выше. Выполни ячейки по порядку. Сравниваем 12 и 31 лист на одном разбиении квартир. С 31 листом MAE вышла 64.52 £, с 12 получилось 65.36 £. Лондон всё ещё дорогой, зато теперь знаем насколько ошибаемся :)

В mlruns/ лежат параметры, метрики и обученный Pipeline для каждого запуска. В models/ появятся CSV с прогнозами второго варианта по датам.

### Тесты

Установи зависимости командой **pip install -r requirements-test.txt**, затем запусти **pytest** из корня. S3 подменяем, модель обучаем на 60 выдуманных квартирах, API проверяем через TestClient.

### GitHub Actions

На каждый push и pull request в Actions запускается pytest на Ubuntu с Python 3.12. [Посмотреть запуски](https://github.com/maccheiz/MLOps-HW/actions/workflows/tests.yml).

### Streamlit

```bash
pip install streamlit==1.68.0
streamlit run app.py
```

Открой http://localhost:8501. После запуска ноутбука автоматически сравниваются первый и последний CSV из models/ по дате. Можно загрузить свои файлы в «Было» и «Стало». Нужен столбец prediction или price с ценой за ночь в фунтах.

Для пробы сохрани в CSV:

```csv
prediction
80
115
230
```

На первом графике сравниваем доли квартир в одинаковых ценовых интервалах, на втором смотрим цены по процентилям. Так видно, уехали цены у всех квартир или только у самых дорогих.
