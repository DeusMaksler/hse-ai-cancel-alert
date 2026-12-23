# Cancel Alert · база данных и авторизация

## Локальный запуск в PowerShell

В корне репозитория с Python 3.12 и активным виртуальным окружением выполните

```powershell
python -m pip install -r requirements-db-test.txt
$env:JWT_SECRET = python -c "import secrets; print(secrets.token_hex(32))"
python -m alembic upgrade head
python -m uvicorn app.main:app
```

Откройте http://127.0.0.1:8000/docs. По умолчанию SQLite сохраняет данные в cancel.db.
Для PostgreSQL задайте DATABASE_URL в формате
`postgresql+psycopg://user:password@host:5432/cancel_alert` до запуска миграций.
База должна существовать. Для постоянных настроек скопируйте .env.example в .env
и укажите случайный JWT_SECRET. При смене ключа старые токены перестают действовать.
Срок действия по умолчанию 30 минут. Переменные процесса имеют приоритет над .env.

## Проверка через Swagger

1. В POST /auth/register отправьте JSON с полями username и password.
   Логин содержит 3–64 латинские буквы, цифры или символы _.-
   и приводится к нижнему регистру. Длина пароля от 8 до 128 символов.
2. Передайте те же данные в POST /auth/login. Скопируйте значение access_token.
3. В Authorize вставьте сам токен. Проверьте GET /auth/me и GET /history.
   До первого прогноза история пуста. Без токена оба маршрута возвращают 401.
4. GET /history?risk_level=high&limit=10&offset=0 возвращает последние записи
   пользователя и total до пагинации. Доступен фильтр model_version.
   DELETE /history/{prediction_id} удаляет свою запись (204).
   Чужая и отсутствующая записи дают одинаковый ответ 404.

## Подключение части 1

В app/main.py подключены роутеры app.auth и app.history.
В обработчик POST /forward добавьте параметры db: DB и user: CurrentUser.
FastAPI получит сессию и владельца по JWT. После успешного расчёта вызовите

```python
from app.auth import DB, CurrentUser
from app.history import save_prediction
from app.schemas import Forecast, Thresholds

# Внутри обработчика booking является валидированной схемой Pydantic v2.
forecast = Forecast(
    cancel_probability=probability,
    model_version=version,
    thresholds=Thresholds(medium=medium_threshold, high=high_threshold),
)
item = save_prediction(db, user, booking, forecast)
```

Передавайте плоскую схему брони без персональных данных, целевой переменной
и полей, недоступных на момент прогноза. Даты сериализуются в ISO.
Версия, вероятность и пороги поступают от модели на сервере.
При достижении границы включается более высокая категория риска.
Функция фиксирует транзакцию сессии и возвращает HistoryItem с id и risk_level.
Не добавляйте в эту сессию посторонние несохранённые изменения.

## Тесты

`python -m pytest -q tests/test_database_auth.py` создаёт временную SQLite,
применяет и откатывает миграцию. Внутренний маршрут тестов заменяет вызов модели.
В рабочем приложении нет маршрута для прямой записи произвольных прогнозов.
