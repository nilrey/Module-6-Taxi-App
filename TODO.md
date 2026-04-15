Все задачи выполнены! Вот итоговая структура и что было сделано:

Созданные/изменённые файлы:
Шаг 1 — CI (lint + test)
Файл	Что сделано
.gitlab-ci.yml	Создан с stages: lint, test, train, deploy
pyproject.toml	Добавлен конфиг [tool.ruff] с настройками
Шаг 2 — Train + S3
Файл	Что сделано
src/service/train_and_save_model.py	Реализовано: загрузка данных (локально/S3), предобработка, обучение LinearRegression, сохранение model.pkl, загрузка в S3
src/service/predictor.py	Добавлена загрузка модели из S3 через boto3 с локальным кэшированием
.gitlab-ci.yml → stage train	Установка awscli, обучение, aws s3 cp в бакет
Шаг 3 — Deploy на ВМ
Файл	Что сделано
deploy/uber.service	Создан systemd unit с WorkingDirectory=/home/ubuntu/app
.gitlab-ci.yml → stage deploy	SSH-подключение, копирование кода, скачивание модели из S3, установка unit, systemctl restart
src/service/main.py	Исправлены импорты (src.service.*), добавлена загрузка .env
requirements.txt	Добавлены python-dotenv, boto3
Что нужно настроить в GitLab Variables:
S3_ACCESS_KEY_ID
S3_SECRET_ACCESS_KEY
S3_ENDPOINT_URL (например, https://storage.yandexcloud.net)
S3_BUCKET_NAME / BUCKET_NAME_MODEL
SSH_PRIVATE_KEY (base64-encoded)
REMOTE_LOGIN (например, ubuntu)
REMOTE_SERVER_IP