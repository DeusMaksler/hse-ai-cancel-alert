"""Seed synthetic bookings for a new local demo account."""

import secrets

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import hasher
from app.db import get_engine
from app.history import build_prediction
from app.models import User
from app.schemas import Forecast, Thresholds


class DemoBooking(BaseModel):
    hotel: str
    lead_time: int
    adults: int
    total_nights: int


def seed_demo(username: str) -> str | None:
    with Session(get_engine()) as db, db.begin():
        if db.scalar(select(User.id).where(User.username == username)) is not None:
            return None
        password = secrets.token_urlsafe(18)
        user = User(username=username, password_hash=hasher.hash(password))
        db.add(user)
        db.flush()
        for hotel, days, nights, probability in [
            ("City Hotel", 4, 2, 0.12),
            ("Resort Hotel", 48, 7, 0.45),
            ("City Hotel", 110, 3, 0.81),
        ]:
            booking = DemoBooking(
                hotel=hotel, lead_time=days, adults=2, total_nights=nights
            )
            forecast = Forecast(
                cancel_probability=probability,
                model_version="demo-synthetic-v1",
                thresholds=Thresholds(medium=0.3, high=0.7),
            )
            db.add(build_prediction(user, booking, forecast))
    return password


if __name__ == "__main__":
    username = "demo_" + secrets.token_hex(4)
    password = seed_demo(username)
    if password is None:
        raise SystemExit("Account already exists. No changes.")
    print("Synthetic examples only. Keep these local credentials private.")
    print(f"username: {username}")
    print(f"password: {password}")
