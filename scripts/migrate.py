"""Migrate the Compose database and grant the API only its runtime permissions."""

import os

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql


def main() -> None:
    password = os.environ["APP_DB_PASSWORD"]
    if not password or password == os.environ["PGPASSWORD"]:
        raise ValueError("Set distinct database passwords for migrations and the API")

    command.upgrade(Config("alembic.ini"), "head")
    # libpq uses the same PG* environment as Alembic. Keep plaintext out of SQL.
    with psycopg.connect() as db:
        if not db.execute("SELECT 1 FROM pg_roles WHERE rolname = 'cancel_api'").fetchone():
            db.execute("CREATE ROLE cancel_api LOGIN")
        verifier = db.pgconn.encrypt_password(password.encode(), b"cancel_api", b"scram-sha-256")
        db.execute(
            sql.SQL("ALTER ROLE cancel_api PASSWORD {}").format(sql.Literal(verifier.decode()))
        )
        db.execute("GRANT USAGE ON SCHEMA public TO cancel_api")
        db.execute("GRANT SELECT, INSERT ON users TO cancel_api")
        db.execute("GRANT SELECT, INSERT, DELETE ON predictions TO cancel_api")
        db.execute("GRANT USAGE ON SEQUENCE users_id_seq, predictions_id_seq TO cancel_api")


if __name__ == "__main__":
    main()
