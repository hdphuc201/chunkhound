"""Contract: embedding work and expansion read the configured dimension table.

Issue #809 — vectors live in one ``embeddings_{dims}`` table per dimension.
After a model switch back to an earlier model at new dimensions (A@4 -> B ->
A@8), chunks that still hold A@4 rows must be embedded again at 8 dimensions,
because search reads only ``embeddings_8``. Rows at other dimensions stay in
place, and when the configured dimensions are unknown every table still counts.
"""

from pathlib import Path

import pytest

from tests.contracts.mock_embed import MOCK_DIMS, MockEmbeddingProvider

_STALE_DIMS = 4
_CHUNKS = 4


class _UnknownDimsProvider(MockEmbeddingProvider):
    """A custom-endpoint model that learns its dimensions from its first reply."""

    supported_dimensions: tuple[int, ...] = ()


def _open_provider(tmp_path: Path):
    from chunkhound.providers.database.duckdb_provider import DuckDBProvider

    provider = DuckDBProvider(db_path=tmp_path / "test.duckdb", base_directory=tmp_path)
    provider.connect()
    return provider


def _seed_chunks(provider) -> None:
    provider.connection.execute(
        "INSERT INTO files (id, path, name, content_hash) "
        "VALUES (1, 'src/app.py', 'app.py', 'aaa')"
    )
    provider.connection.executemany(
        "INSERT INTO chunks "
        "(id, file_id, code, symbol, chunk_type, start_line, end_line) "
        "VALUES (?, 1, ?, ?, 'function', ?, ?)",
        [
            (cid, f"def func_{cid}(): pass", f"func_{cid}", cid, cid)
            for cid in range(1, _CHUNKS + 1)
        ],
    )


def _insert_rows(provider, dims: int, rows: dict[int, list[float]]) -> None:
    provider._ensure_embedding_table_exists(dims)
    provider.connection.executemany(
        f"INSERT INTO embeddings_{dims} "
        "(chunk_id, provider, model, embedding, dims) VALUES (?, ?, ?, ?, ?)",
        [
            (
                cid,
                MockEmbeddingProvider.name,
                MockEmbeddingProvider.model,
                vector,
                dims,
            )
            for cid, vector in rows.items()
        ],
    )


def _chunk_ids_in(provider, dims: int) -> set[int]:
    rows = provider.connection.execute(
        f"SELECT chunk_id FROM embeddings_{dims}"
    ).fetchall()
    return {row[0] for row in rows}


@pytest.mark.asyncio
async def test_chunks_with_only_other_dims_vectors_are_embedded_at_configured_dims(
    tmp_path: Path,
):
    pytest.importorskip("duckdb")
    from chunkhound.services.embedding_service import EmbeddingService

    provider = _open_provider(tmp_path)
    try:
        _seed_chunks(provider)
        stale = {cid: [0.5] * _STALE_DIMS for cid in range(1, _CHUNKS + 1)}
        _insert_rows(provider, _STALE_DIMS, stale)

        service = EmbeddingService(
            database_provider=provider,
            embedding_provider=MockEmbeddingProvider(),
        )
        result = await service.generate_missing_embeddings()

        assert result["status"] == "success", result
        assert result["generated"] == _CHUNKS
        assert _chunk_ids_in(provider, MOCK_DIMS) == set(stale)
        # Rows at other dimensions are left alone (#809 non-goal: no removal).
        assert _chunk_ids_in(provider, _STALE_DIMS) == set(stale)
    finally:
        provider.disconnect(skip_checkpoint=True)


@pytest.mark.asyncio
async def test_unknown_configured_dims_still_count_vectors_in_every_table(
    tmp_path: Path,
):
    pytest.importorskip("duckdb")
    from chunkhound.services.embedding_service import EmbeddingService

    provider = _open_provider(tmp_path)
    try:
        _seed_chunks(provider)
        _insert_rows(
            provider,
            _STALE_DIMS,
            {cid: [0.5] * _STALE_DIMS for cid in range(1, _CHUNKS + 1)},
        )

        service = EmbeddingService(
            database_provider=provider,
            embedding_provider=_UnknownDimsProvider(),
        )
        result = await service.generate_missing_embeddings()

        assert result["generated"] == 0, result
        assert not provider._table_exists(f"embeddings_{MOCK_DIMS}")
    finally:
        provider.disconnect(skip_checkpoint=True)


def test_expansion_reads_only_the_configured_dims_table(tmp_path: Path):
    """A chunk with vectors at two dimensions expands in the configured space."""
    pytest.importorskip("duckdb")

    provider = _open_provider(tmp_path)
    try:
        _seed_chunks(provider)
        unit = [1.0] + [0.0] * (MOCK_DIMS - 1)
        # Chunk 1 holds both a stale and a current vector; chunk 2 only a
        # current one, chunk 3 only a stale one.
        _insert_rows(provider, MOCK_DIMS, {1: unit, 2: unit})
        stale_unit = [1.0] + [0.0] * (_STALE_DIMS - 1)
        _insert_rows(provider, _STALE_DIMS, {1: stale_unit, 3: stale_unit})

        neighbours = provider.find_similar_chunks(
            chunk_id=1,
            provider=MockEmbeddingProvider.name,
            model=MockEmbeddingProvider.model,
            limit=10,
            dims=MOCK_DIMS,
        )

        assert {row["chunk_id"] for row in neighbours} == {2}
    finally:
        provider.disconnect(skip_checkpoint=True)
