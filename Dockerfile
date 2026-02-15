FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
WORKDIR /code
RUN apt-get update && apt-get install -y build-essential libpq-dev
COPY requirements.txt /code/
RUN pip install --upgrade pip && pip install -r requirements.txt
COPY . /code/
ENV DJANGO_SETTINGS_MODULE=ml_platform.settings
CMD ["gunicorn", "ml_platform.wsgi:application", "--bind", "0.0.0.0:8000"]
