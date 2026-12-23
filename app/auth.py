from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .db import get_db, settings
from .models import User
from .schemas import Credentials, Profile, Token

router = APIRouter(prefix="/auth", tags=["Авторизация"])
DB = Annotated[Session, Depends(get_db)]
bearer = HTTPBearer(auto_error=False)
hasher = PasswordHasher()
_dummy = hasher.hash("dummy")


def unauthorized():
    return HTTPException(
        401, "Требуется авторизация", headers={"WWW-Authenticate": "Bearer"}
    )


def current_user(
    db: DB, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> User:
    if not credentials:
        raise unauthorized()
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings().jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            options={"require": ["sub", "iat", "exp"]},
        )
        uid = int(payload["sub"])
        if not 0 < uid <= 2147483647:
            raise ValueError
    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise unauthorized()
    user = db.get(User, uid)
    if not user or not user.is_active:
        raise unauthorized()
    return user


CurrentUser = Annotated[User, Depends(current_user)]


@router.post(
    "/register",
    response_model=Profile,
    status_code=201,
    responses={409: {"description": "Логин занят"}},
)
def register(data: Credentials, db: DB):
    user = User(
        username=data.username.lower(),
        password_hash=hasher.hash(data.password.get_secret_value()),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Логин занят") from None
    return user


@router.post("/login", responses={401: {"description": "Ошибка входа"}})
def login(data: Credentials, db: DB) -> Token:
    user = db.scalar(select(User).where(User.username == data.username.lower()))
    try:
        hasher.verify(
            user.password_hash if user else _dummy, data.password.get_secret_value()
        )
    except VerifyMismatchError:
        raise unauthorized() from None
    if not user or not user.is_active:
        raise unauthorized()
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "sub": str(user.id),
            "iat": now,
            "exp": now + timedelta(minutes=settings().access_token_minutes),
        },
        settings().jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    return Token(access_token=token)


@router.get(
    "/me", response_model=Profile, responses={401: {"description": "Нужен JWT"}}
)
def me(user: CurrentUser):
    return user
