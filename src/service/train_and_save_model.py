import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
import os
import boto3


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Выполняет предобработку данных о поездках Uber."""
    # 1. Фильтрация по стоимости и пассажирам
    df_filtered = df[
        (df["fare_amount"] > 0)
        & (df["passenger_count"] > 0)
        & (df["passenger_count"] <= 6)
    ].copy()

    # 2. Создание нового признака 'distance'
    df_filtered["distance"] = np.sqrt(
        (df_filtered["dropoff_longitude"] - df_filtered["pickup_longitude"]) ** 2
        + (df_filtered["dropoff_latitude"] - df_filtered["pickup_latitude"]) ** 2
    )
    final_features = df_filtered[["distance", "passenger_count"]]
    return final_features


def download_dataset_from_s3() -> pd.DataFrame:
    """Скачивает датасет из S3 или загружает локально."""
    access_key = os.getenv("S3_ACCESS_KEY_ID")
    secret_key = os.getenv("S3_SECRET_ACCESS_KEY")
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    bucket_name = os.getenv("S3_BUCKET_NAME")
    data_key = os.getenv("S3_DATA_KEY", "data/uber.csv")

    local_path = Path(__file__).resolve().parent.parent / "uber.csv"

    # Пробуем скачать из S3, если есть доступ
    if all([access_key, secret_key, bucket_name]):
        s3_client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="ru-central1",
        )
        try:
            s3_client.download_file(bucket_name, data_key, str(local_path))
            print(f"Датасет загружен из S3: s3://{bucket_name}/{data_key}")
        except Exception as e:
            print(f"Не удалось загрузить из S3 ({e}), используем локальный файл.")
    else:
        print("S3 креды не настроены, используем локальный файл.")

    if not local_path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {local_path}")

    return pd.read_csv(local_path)


def upload_model_to_s3(model_path: Path) -> None:
    """Загружает обученную модель в S3."""
    access_key = os.getenv("S3_ACCESS_KEY_ID")
    secret_key = os.getenv("S3_SECRET_ACCESS_KEY")
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    bucket_name = os.getenv("BUCKET_NAME_MODEL") or os.getenv("S3_BUCKET_NAME")

    if not all([access_key, secret_key, bucket_name]):
        print("S3 креды не настроены, модель не будет загружена в S3.")
        return

    s3_client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="ru-central1",
    )

    s3_path = "model/model.pkl"
    s3_client.upload_file(str(model_path), bucket_name, s3_path)
    print(f"Модель загружена в S3: s3://{bucket_name}/{s3_path}")


def main():
    # Загрузка данных
    print("Загрузка данных...")
    df = download_dataset_from_s3()
    print(f"Загружено {len(df)} строк.")

    # Предобработка
    print("Предобработка данных...")
    X = preprocess_data(df)
    y = df[df["fare_amount"] > 0]["fare_amount"][: len(X)]

    # Фичи и таргет
    print("Разделение на обучающую и тестовую выборки...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Инициализация и обучение модели
    print("Обучение модели...")
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Предсказания на тестовой выборке
    y_pred = model.predict(X_test)

    # Вычисление метрик
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(
        f"Эксперимент завершён. Метрики модели: RMSE={rmse:.3f}, MAE={mae:.3f}, R2={r2:.3f}"
    )

    # Сохранение модели
    model_dir = Path(__file__).resolve().parent.parent.parent
    model_path = model_dir / "model.pkl"
    joblib.dump(model, model_path)
    print(f"Модель сохранена: {model_path}")

    # Загрузка модели в S3
    upload_model_to_s3(model_path)


if __name__ == "__main__":
    main()
