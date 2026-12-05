FROM python:3.12-slim

WORKDIR /app

COPY train/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train/train.py .

ENV MODEL_PATH=/models/model.pkl

CMD ["python", "train.py"]
