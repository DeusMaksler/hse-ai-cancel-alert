# Cancel Alert · база данных и авторизация

## Локальный запуск в PowerShell

В корне репозитория с Python 3.12 и активным виртуальным окружением выполните

```powershell
python -m pip install -r requirements-db-test.txt
$env:JWT_SECRET = python -c "import secrets; print(secrets.token_hex(32))"
python -m alembic upgrade head
python -m scripts.seed_demo
python -m uvicorn app.main:app
```

Откройте http://127.0.0.1:8000/docs. По умолчанию SQLite сохраняет данные в cancel.db.
Для постоянных настроек скопируйте .env.example в .env и задайте собственный
случайный JWT_SECRET. При смене ключа старые токены перестают действовать.
Срок действия по умолчанию 30 минут. Переменные процесса имеют приоритет над .env.
Для контейнера задайте DATABASE_URL=sqlite:////data/cancel.db и подключите
постоянный том к /data с правами записи для пользователя приложения.

## Демонстрация без ML-модели

Команда `python -m scripts.seed_demo` необязательна. Каждый запуск создаёт
нового пользователя в выбранной базе и выводит его случайные логин и пароль.
Запускайте только на локальной демонстрационной базе. Для отдельной базы
до миграции задайте `$env:DATABASE_URL = "sqlite:///./demo.db"`.

Скопируйте реквизиты из терминала в POST /auth/login. Вставьте access_token
в Authorize. GET /history покажет три синтетические записи demo-synthetic-v1
с вероятностями 0.81, 0.45 и 0.12. Фильтр risk_level=high оставит одну.
Это заранее заданные примеры для проверки хранения и фильтрации.
После удаления записи по её id ожидается 204, при повторе 404.
Для проверки изоляции зарегистрируйте второго пользователя и смените токен.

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

В app/main.py подключены роутеры app.auth и app.history. Пример для модуля
части 1 предполагает, что команда определила Booking и predict в своём ML-модуле.
Функция predict должна возвращать Forecast с вероятностью, версией модели и порогами.

```python
from fastapi import APIRouter
from app.auth import DB, CurrentUser
from app.history import save_prediction
from app.schemas import Forecast, HistoryItem
from app.ml import Booking, predict  # модуль части 1

router = APIRouter()

@router.post("/forward")
def forward(booking: Booking, db: DB, user: CurrentUser) -> HistoryItem:
    forecast: Forecast = predict(booking)
    return save_prediction(db, user, booking, forecast)
```

Подключите роутер через app.include_router в app/main.py.
Пользователь определяется по подписи и сроку действия JWT. Не принимайте
user_id из тела запроса. При ошибке модели не вызывайте save_prediction.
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
