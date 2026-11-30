import pytest

from scripts.load_database import validate_load_target


def test_local_loader_keeps_existing_database_allowlist():
    validate_load_target("postgresql://user:secret@localhost:5432/olist_bdi")
    with pytest.raises(SystemExit, match="local loads only"):
        validate_load_target("postgresql://user:secret@localhost:5432/other_db")
    with pytest.raises(SystemExit, match="must identify a PostgreSQL"):
        validate_load_target("sqlite://")


def test_remote_loader_requires_explicit_opt_in_and_exact_target():
    url="postgresql://user:secret@ep-example.neon.tech:5432/appdb?sslmode=require"
    with pytest.raises(SystemExit, match="disabled by default"):
        validate_load_target(url,environ={})
    with pytest.raises(SystemExit, match="disabled by default"):
        validate_load_target(url,environ={
            "ALLOW_REMOTE_DATABASE_LOAD":"yes",
            "DATABASE_LOAD_CONFIRM_TARGET":"ep-example.neon.tech:5432/other_db",
        })
    validate_load_target(url,environ={
        "ALLOW_REMOTE_DATABASE_LOAD":"yes",
        "DATABASE_LOAD_CONFIRM_TARGET":"ep-example.neon.tech:5432/appdb",
    })
