"""Owned index-format version, independent of package release versions.

The native backend keeps equal copies in src/db/duckdb_backend/schema.rs;
tests/contracts/test_index_format_parity.py fails when they drift.
"""

INDEX_FORMAT_VERSION = 1
# Databases created before the format was stamped carry no version row.
LEGACY_INDEX_FORMAT_VERSION = 1


class IndexFormatError(RuntimeError):
    """An index this version of ChunkHound cannot safely open."""


def require_supported(version: int) -> None:
    """Refuse a stored format other than the one this version writes."""
    if type(version) is not int or version != INDEX_FORMAT_VERSION:
        raise IndexFormatError(
            "Unsupported index format; upgrade ChunkHound or rebuild"
        )
