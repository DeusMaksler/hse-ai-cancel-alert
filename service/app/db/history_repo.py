"""History repository stub.

Contract for participant 2: implement saving of prediction results here
(SQLAlchemy + PostgreSQL). Signature must stay unchanged; see
``service/docs/contracts.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.schemas.prediction import BookingInput, PredictionResult

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def add_prediction(
    db: Session | None,
    user_id: int,
    booking: BookingInput,
    result: PredictionResult,
) -> None:
    """Stub: does nothing until participant 2 implements persistence."""
    return None
