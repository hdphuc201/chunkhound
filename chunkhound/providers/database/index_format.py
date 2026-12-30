"""Read-only index-format inspection, run before a database is changed.

The native backend runs the same checks when it opens a database
(``src/db/duckdb_backend/format.rs``). The messages are the same, so a user
gets the same guidance from either path.
"""

import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb

from chunkhound.core.index_format import (
    LEGACY_INDEX_FORMAT_VERSION,
    IndexFormatError,
    require_supported,
)

INSPECTION_FAILED = (
    "Cannot safely inspect index; format compatibility is unknown, so automatic "
    "recovery is blocked. Some healthy WALs require writes to replay and cannot "
    "be inspected read-only. Preserve the database and any WAL/recovery files. "
    "Restore a known-good complete index or recover a copy using compatible "
    "DuckDB/VSS tooling, then retry. Reopening writable does not bypass this check."
)
WAL_VSS_UNAVAILABLE = (
    "Cannot safely inspect index: WAL is present but local DuckDB VSS support "
    "could not be loaded or configured; format compatibility is unknown, so "
    "automatic recovery is blocked. Preserve the database and any WAL/recovery "
    "files. Make a compatible VSS extension available using an explicit setup "
    "operation, then retry. Reopening writable does not bypass this check."
)

_SWAP_INTENT_SUFFIX = ".swap_intent"

_LOCK_OR_PERMISSION_MARKERS = (
    "could not set lock",
    "conflicting lock",
    "being used by another process",
    "permission denied",
)
# DuckDB's answer when this process already has the file open.
_ALREADY_OPEN_IN_PROCESS = "unique file handle conflict"
_INTEGER_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT"}

# Direct engine primitives, bound to the system catalog: information_schema
# views and unqualified helpers can be shadowed by objects in the database.
_SCHEMA_VERSION_KINDS = (
    "SELECT system.main.count(*), "
    "system.main.count(*) FILTER (WHERE table_type='BASE TABLE') "
    "FROM (SELECT database_name, schema_name, table_name, "
    "'BASE TABLE' AS table_type FROM system.main.duckdb_tables() "
    "UNION ALL SELECT database_name, schema_name, view_name, "
    "'VIEW' AS table_type FROM system.main.duckdb_views()) "
    "WHERE database_name=? AND schema_name='main' "
    "AND system.main.translate(table_name, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
    "'abcdefghijklmnopqrstuvwxyz')='schema_version'"
)
# DuckDB leaves is_generated unset, so read the canonical DDL with quoted
# identifiers and literals removed.
_SCHEMA_VERSION_GENERATED = (
    "SELECT system.main.regexp_matches("
    "system.main.regexp_replace(sql, ?, ' ', 'g'), '\\bGENERATED\\s+ALWAYS\\s+AS\\b') "
    "FROM system.main.duckdb_tables() "
    "WHERE database_name=? AND schema_name='main' "
    "AND system.main.translate(table_name, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
    "'abcdefghijklmnopqrstuvwxyz')='schema_version'"
)
_QUOTED = "\"(?:[^\"]|\"\")*\"|'(?:[^']|'')*'"


def _is_lock_or_permission_error(error: BaseException) -> bool:
    """A lock or permission failure is an operating condition, not a format
    unknown: callers such as the CLI lock-conflict handling match its text."""
    message = str(error).lower()
    return any(marker in message for marker in _LOCK_OR_PERMISSION_MARKERS)


@contextmanager
def _format_unknown_on_engine_error() -> Iterator[None]:
    try:
        yield
    except duckdb.Error as error:
        if _is_lock_or_permission_error(error):
            raise
        raise IndexFormatError(INSPECTION_FAILED) from error


def check_index_format(conn: Any, catalog: str) -> None:
    """Refuse a catalog whose stored format this ChunkHound cannot use.

    Reads metadata only; a catalog without ``schema_version`` predates the stamp.
    """
    with _format_unknown_on_engine_error():
        present, physical = conn.execute(_SCHEMA_VERSION_KINDS, [catalog]).fetchone()
        if present != physical:
            raise IndexFormatError(
                "Invalid stored index format: schema_version must be a physical table"
            )
        version = LEGACY_INDEX_FORMAT_VERSION
        if present:
            (generated,) = conn.execute(
                _SCHEMA_VERSION_GENERATED, [_QUOTED, catalog]
            ).fetchone()
            if generated:
                raise IndexFormatError(
                    "Owned metadata requires stored columns, not generated columns"
                )
            table = '"' + catalog.replace('"', '""') + '".main.schema_version'
            # Only plain integer columns count: a cast would accept booleans,
            # decimals or numeric strings.
            rows = conn.execute(
                "SELECT system.main.typeof(version), CAST(version AS VARCHAR) "
                f"FROM {table}"
            ).fetchall()
            for kind, stored in rows:
                value = int(stored) if stored is not None and stored.isdigit() else 0
                if kind not in _INTEGER_TYPES or value < 1:
                    raise IndexFormatError("Invalid stored index format")
                version = max(version, value)
        require_supported(version)


def check_live_index_format(conn: Any, path: Path | str) -> None:
    """Check the database at ``path`` that a newly opened ``conn`` points at."""
    try:
        with _format_unknown_on_engine_error():
            (catalog,) = conn.execute(
                "SELECT system.main.current_database()"
            ).fetchone()
        check_index_format(conn, catalog)
    except IndexFormatError as error:
        raise IndexFormatError(_naming(Path(path), str(error))) from error


def _inspection_connection() -> Any:
    # No extension downloads and no spill files while inspecting.
    return duckdb.connect(
        ":memory:",
        config={
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
            "temp_directory": "",
        },
    )


def _attach_read_only(conn: Any, path: Path) -> None:
    escaped = str(path).replace("'", "''")
    conn.execute(f"ATTACH '{escaped}' AS inspected (READ_ONLY)")


def _inspect_candidate(path: Path) -> None:
    with _inspection_connection() as conn:
        try:
            _attach_read_only(conn, path)
        except duckdb.Error as error:
            if _is_lock_or_permission_error(error):
                raise
            if _ALREADY_OPEN_IN_PROCESS in str(error).lower():
                # A connection in this process holds the file, and its format
                # was checked when it opened. A new connection shares that
                # database, and check_live_index_format covers it.
                return
        else:
            check_index_format(conn, "inspected")
            return
    # A plain attach failed. Only a WAL that needs an extension to replay
    # justifies loading VSS; otherwise the file cannot be inspected.
    if not Path(str(path) + ".wal").exists():
        raise IndexFormatError(INSPECTION_FAILED)
    with _inspection_connection() as conn:
        try:
            # LOAD only: never install an extension while inspecting.
            conn.execute("LOAD vss")
            conn.execute("SET hnsw_enable_experimental_persistence = true")
        except duckdb.Error as error:
            raise IndexFormatError(WAL_VSS_UNAVAILABLE) from error
        with _format_unknown_on_engine_error():
            _attach_read_only(conn, path)
        check_index_format(conn, "inspected")


def _non_empty_file(path: Path) -> bool:
    try:
        status = path.stat()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise IndexFormatError(_naming(path, INSPECTION_FAILED)) from error
    return stat.S_ISREG(status.st_mode) and status.st_size > 0


def _swap_phase(live: Path) -> str | None:
    """The phase in a Rust compaction's ``.swap_intent``, or None without one."""
    intent = Path(str(live) + _SWAP_INTENT_SUFFIX)
    try:
        return intent.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError):
        # Recovery refuses an unreadable intent itself, naming the file.
        return ""


def _files_recovery_may_open(live: Path) -> list[Path]:
    """The live file, and each leftover that compaction recovery would promote.

    Narrower than the native preflight, which inspects every leftover: one
    that Python recovery deletes is never opened, so it is not inspected.
    See ``DuckDBConnectionManager._recover_interrupted_compaction``.
    """
    files = [live]
    phase = _swap_phase(live)
    if phase is not None:
        # pre-swap and phase1 restore ``.old`` and delete a partial ``.compact``;
        # phase2 promotes ``.compact``.
        files.append(Path(str(live) + ".old"))
        if phase not in ("pre-swap", "phase1"):
            files.append(Path(str(live) + ".compact"))
    if not _non_empty_file(live):
        # A legacy Python compaction backup replaces only a missing live file;
        # otherwise it, like ``.compact_new``, is deleted.
        files.append(Path(str(live) + ".compact_backup"))
    return files


def preflight_duckdb(path: Path | str) -> None:
    """Inspect the database, and every file compaction recovery would promote,
    before recovery or a writable open changes them.

    The caller holds a lease on ``path``.
    """
    if str(path) == ":memory:":
        return
    for candidate in _files_recovery_may_open(Path(path)):
        if not _non_empty_file(candidate):
            continue
        try:
            _inspect_candidate(candidate)
        except IndexFormatError as error:
            raise IndexFormatError(_naming(candidate, str(error))) from error


def _naming(path: Path, message: str) -> str:
    return f"{message} (database: {path})"
