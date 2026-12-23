# Контракты для частей 2 и 3

Эти модули текущей часть написана заглушками. Контракты зафиксированы здесь, так как часть 2 (БД, JWT) и часть 3 (Docker, `/health`, тесты, README) работают с ними поверх.

## `app/core/security.py`

```python
class CurrentUser(BaseModel):
    id: int
    username: str


def get_current_user() -> CurrentUser:
    return CurrentUser(id=1, username="demo")
```

- Сигнатура и модель `CurrentUser` не меняются. Участник 2 заменяет тело `get_current_user` на проверку JWT: при невалидном/отсутствующем токене возвращается HTTP 401.

## `app/db/session.py`

```python
def get_db() -> Iterator["Session | None"]:
    yield None
```

- Аннотация `Session | None`; пока ничего не выдаёт (yield None). Участник 2 подключает SQLAlchemy и выдаёт сессию.

## `app/db/history_repo.py`

```python
def add_prediction(db, user_id: int, booking: BookingInput, result: PredictionResult) -> None:
    return None
```

- Пока ничего не делает. Участник 2 реализует сохранение предсказания для пользователя `user_id` по броню `booking` и результат `result`.

## `app/services/prediction.py`

```python
class PredictionService:
    def predict(self, booking: BookingInput) -> PredictionResult: ...
    def info(self) -> InfoOut: ...
```

- Экземпляр создаётся один раз при старте (lifespan) и доступен через `Depends(get_prediction_service)`.
- Если модель не загрузилась, `get_prediction_service` кидает `HTTPException(503)`.
- `PredictionResult` имеет поля: `probability_cancel: float`, `predicted_cancel: bool`, `threshold: float`, `model_version: str`.

## Переменные окружения

Задокументированы в `.env.example`:

- `MODEL_PATH` — путь к `model.joblib` (по умолчанию `service/artifacts/model.joblib`);
- `META_PATH` — путь к `model_meta.json`;
- `THRESHOLD` — порог для `predicted_cancel` (по умолчанию `0.5`).

## Команда обучения

Из каталога `service/`:

```bash
python -m app.ml.train
```

- Без флага модель обучается на всех очищенных данных (119 208 строк).
- Флаг `--fit-on train` обучает только на train-части хронологического сплита (56 308 строк); в `model_meta.json` сохраняются метрики валидации, поэтому метрики для `/info` можно проверить и этим режимом.

## Структура сервиса (часть 1)

```
service/
  app/
    main.py, core/config.py, core/security.py,
    db/session.py, db/history_repo.py,
    routers/info.py, routers/forward.py,
    schemas/prediction.py,
    services/prediction.py,
    ml/features.py, ml/train.py
  artifacts/   # model.joblib, model_meta.json (после обучения)
  data/        # hotels.csv (создаётся командой обучения, не коммитится)
  tests/test_prediction_service.py
```
