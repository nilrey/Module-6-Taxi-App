import os
from pathlib import Path
import joblib
import boto3
from botocore.exceptions import ClientError


def load_model() -> object:
    """Загружает модель из S3 или локального кэша."""
    model_dir = Path(__file__).resolve().parent
    model_path = model_dir / "model.pkl"

    # Проверяем наличие локальной копии
    if not model_path.exists():
        _download_model_from_s3(model_path)

    return joblib.load(model_path)


def _download_model_from_s3(model_path: Path) -> None:
    """Скачивает модель из S3 бакета."""
    access_key = os.getenv("S3_ACCESS_KEY_ID")
    secret_key = os.getenv("S3_SECRET_ACCESS_KEY")
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    bucket_name = os.getenv("BUCKET_NAME_MODEL") or os.getenv("S3_BUCKET_NAME")

    if not all([access_key, secret_key, bucket_name]):
        raise RuntimeError(
            "Не настроены переменные окружения для S3: "
            "S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, BUCKET_NAME_MODEL"
        )

    s3_client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="ru-central1",
    )

    try:
        s3_client.download_file(bucket_name, "model/model.pkl", str(model_path))
    except ClientError as e:
        raise RuntimeError(
            f"Ошибка загрузки модели из S3 бакета '{bucket_name}': {e}"
        ) from e
