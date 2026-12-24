FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_URL=sqlite:////data/cancel.db

WORKDIR /app
RUN useradd --uid 10001 --create-home --home-dir /data --shell /usr/sbin/nologin app

COPY requirements-db.txt ./
RUN python -m pip install --no-cache-dir -r requirements-db.txt

COPY alembic.ini ./
COPY migrations/ migrations/
COPY scripts/__init__.py scripts/migrate.py scripts/
COPY app/ app/
COPY artifacts/model.joblib artifacts/model_meta.json artifacts/

FROM base AS test
COPY requirements-db-test.txt ./
RUN python -m pip install --no-cache-dir -r requirements-db-test.txt
COPY pyproject.toml ./
COPY scripts/ scripts/
COPY tests/ tests/
COPY examples/booking.json examples/
USER app
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM base AS runtime
USER app
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
