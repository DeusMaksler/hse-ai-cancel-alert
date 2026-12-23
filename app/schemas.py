from datetime import datetime, timezone
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{3,64}$")
    password: SecretStr = Field(min_length=8, max_length=128)


class Profile(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


Risk = Literal["low", "medium", "high"]


class Thresholds(BaseModel):
    medium: float = Field(gt=0, lt=1)
    high: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def ordered(self):
        if self.medium >= self.high:
            raise ValueError("medium must be below high")
        return self


class Forecast(BaseModel):
    cancel_probability: float = Field(ge=0, le=1)
    model_version: str = Field(min_length=1, max_length=128)
    thresholds: Thresholds

    @property
    def risk_level(self) -> Risk:
        if self.cancel_probability >= self.thresholds.high:
            return "high"
        return "medium" if self.cancel_probability >= self.thresholds.medium else "low"


class HistoryItem(BaseModel):
    cancel_probability: float
    risk_level: Risk
    model_version: str
    thresholds: Thresholds
    model_config = ConfigDict(from_attributes=True)
    id: int
    input_data: dict[str, str | int | float | bool | None]
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def utc(cls, value: datetime):
        # SQLite returns naive UTC timestamps.
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class HistoryPage(BaseModel):
    total: int
    items: list[HistoryItem]
