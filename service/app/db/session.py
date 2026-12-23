"""Database session stub.

Contract for participant 2: replace the ``yield None`` with a real SQLAlchemy
session (the annotation is already ``Session | None``). The function must stay
a FastAPI dependency yielding a session; see ``service/docs/contracts.md``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def get_db() -> Iterator[Session | None]:
    """Stub: yields ``None`` until SQLAlchemy is wired up by participant 2."""
    yield None
