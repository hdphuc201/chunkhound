"""Contract: ChunkHound refuses an index format it cannot use before it changes
the database (#760). The native backend runs the same check (format.rs)."""

import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.core.index_format import INDEX_FORMAT_VERSION, IndexFormatError
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from tests.utils.windows_subprocess import get_safe_subprocess_env


def _create_index(db: Path, root: Path) -> None:
    provider = DuckDBProvider(db, root)
    provider.connect()
    provider.close()


def _stored_formats(db: Path) -> list[int]:
    with duckdb.connect(str(db), read_only=True) as conn:
        rows = conn.execute("SELECT version FROM schema_version").fetchall()
    return [row[0] for row in rows]


def _write_newer_format(db: Path) -> None:
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "UPDATE schema_version SET version = ?", [INDEX_FORMAT_VERSION + 1]
        )
        conn.execute("CHECKPOINT")


def _database_files(directory: Path) -> dict[str, tuple[bytes, int]]:
    # The lease file coordinates processes; it is not part of the database.
    return {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.iterdir()
        if path.is_file() and not path.name.endswith(".chunkhound.lock")
    }


def test_fresh_database_is_stamped_with_the_current_format(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"

    _create_index(db, tmp_path)

    assert _stored_formats(db) == [INDEX_FORMAT_VERSION]


def test_database_from_before_the_stamp_still_opens(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    _create_index(db, tmp_path)
    with duckdb.connect(str(db)) as conn:
        conn.execute("DROP TABLE schema_version")

    _create_index(db, tmp_path)

    assert _stored_formats(db) == [INDEX_FORMAT_VERSION]


def test_second_provider_in_the_same_process_opens(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    first = DuckDBProvider(db, tmp_path)
    first.connect()
    try:
        second = DuckDBProvider(db, tmp_path)
        second.connect()
        assert second.is_connected
        second.close()
    finally:
        first.close()


def test_database_from_a_newer_format_is_refused_before_any_write(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    store.mkdir()
    db = store / "chunks.db"
    _create_index(db, tmp_path)
    _write_newer_format(db)
    before = _database_files(store)

    with pytest.raises(IndexFormatError) as refused:
        _create_index(db, tmp_path)

    message = str(refused.value)
    assert "Unsupported index format; upgrade ChunkHound or rebuild" in message
    assert str(db) in message
    assert _database_files(store) == before


def test_newer_format_compaction_backup_is_refused_before_recovery(
    tmp_path: Path,
) -> None:
    # With the live file missing, recovery would promote this backup.
    store = tmp_path / "store"
    store.mkdir()
    db = store / "chunks.db"
    _create_index(db, tmp_path)
    _write_newer_format(db)
    backup = store / "chunks.db.compact_backup"
    db.rename(backup)
    before = _database_files(store)

    with pytest.raises(IndexFormatError, match="Unsupported index format") as refused:
        _create_index(db, tmp_path)

    assert str(backup) in str(refused.value)
    assert not db.exists()
    assert _database_files(store) == before


def test_read_only_open_refuses_a_newer_format(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    _create_index(db, tmp_path)
    _write_newer_format(db)
    provider = DuckDBProvider(db, tmp_path, config=DatabaseConfig(read_only=True))

    with pytest.raises(IndexFormatError, match="Unsupported index format"):
        provider.connect()
    provider.close()


def test_schema_version_view_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    _create_index(db, tmp_path)
    with duckdb.connect(str(db)) as conn:
        conn.execute("DROP TABLE schema_version")
        conn.execute("CREATE VIEW schema_version AS SELECT 1 AS version")

    with pytest.raises(IndexFormatError, match="must be a physical table"):
        _create_index(db, tmp_path)


def test_index_command_reports_an_unsupported_format_and_exits_nonzero(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "app.py").write_text("def f():\n    return 1\n")
    db = tmp_path / "store" / "chunks.db"
    _create_index(db, project)
    _write_newer_format(db)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CHUNKHOUND_")}
    if global_config := os.environ.get("CHUNKHOUND_GLOBAL_CONFIG_FILE"):
        env["CHUNKHOUND_GLOBAL_CONFIG_FILE"] = global_config
    env.update(
        CHUNKHOUND_NO_PROMPTS="1",
        CHUNKHOUND_NO_RICH="1",
        PYTHONPATH=os.pathsep.join(sys.path),
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "chunkhound.api.cli.main",
            "index",
            str(project),
            "--db",
            str(db),
            "--no-embeddings",
        ],
        cwd=project,
        env=get_safe_subprocess_env(env),
        capture_output=True,
        text=True,
        timeout=120,
    )

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "Unsupported index format; upgrade ChunkHound or rebuild" in output
    assert "Traceback" not in output
    assert _stored_formats(db) == [INDEX_FORMAT_VERSION + 1]
