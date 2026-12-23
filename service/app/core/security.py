"""Authentication stub.

Contract for participant 2: replace ``get_current_user`` with real JWT
verification (HTTP 401 on failure). The signature and the ``CurrentUser``
model must stay unchanged; see ``service/docs/contracts.md``.
"""

from __future__ import annotations

from pydantic import BaseModel


class CurrentUser(BaseModel):
    """Identity of the authenticated API user."""

    id: int
    username: str


def get_current_user() -> CurrentUser:
    """Stub: always returns the same demo user."""
    return CurrentUser(id=1, username="demo")
