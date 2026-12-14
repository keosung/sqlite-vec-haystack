# SPDX-FileCopyrightText: 2026-present Keoseong Park <keosung.park@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import logging
import sqlite3
import threading
import types
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlite_vec
from haystack import Document
from haystack.dataclasses import ByteStream, SparseEmbedding
from haystack.document_stores.errors import DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy

from haystack_integrations.document_stores.sqlite_vec import SQLiteVecDocumentStore
from haystack_integrations.document_stores.sqlite_vec import document_store as ds_module


def _doc(id_: str, *, embedding: list[float] | None = None, meta: dict | None = None) -> Document:
    return Document(id=id_, content=f"content of {id_}", meta=meta or {}, embedding=embedding or [0.1, 0.2, 0.3, 0.4])


class TestInit:
    def test_defaults(self, tmp_path: Path):
        store = SQLiteVecDocumentStore(db_path=tmp_path / "x.db")
        assert store.embedding_dim == 768
        assert store.distance_metric == "cosine"
        assert store.db_path == str(tmp_path / "x.db")
        store.close()

    def test_custom_args(self, tmp_path: Path):
        store = SQLiteVecDocumentStore(db_path=tmp_path / "x.db", embedding_dim=384, distance_metric="l2")
        assert store.embedding_dim == 384
        assert store.distance_metric == "l2"
        store.close()

    @pytest.mark.parametrize("bad_metric", ["cosin", "L2", "", "euclidean", "dot"])
    def test_invalid_distance_metric_raises(self, tmp_path: Path, bad_metric: str):
        with pytest.raises(ValueError, match="distance_metric must be one of"):
            SQLiteVecDocumentStore(db_path=tmp_path / "x.db", distance_metric=bad_metric)

    @pytest.mark.parametrize("bad_dim", [0, -1, -128])
    def test_invalid_embedding_dim_raises(self, tmp_path: Path, bad_dim: int):
        with pytest.raises(ValueError, match="embedding_dim must be a positive integer"):
            SQLiteVecDocumentStore(db_path=tmp_path / "x.db", embedding_dim=bad_dim)

    def test_old_sqlite_is_rejected(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 37, 2))
        with pytest.raises(RuntimeError, match=r"needs SQLite 3\.38\.0 or newer.*uses SQLite 3\.37\.2"):
            SQLiteVecDocumentStore(db_path=tmp_path / "x.db")
        assert not (tmp_path / "x.db").exists()

    def test_python_without_extension_loading_is_rejected(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # e.g. the python.org installer for macOS, whose sqlite3.Connection lacks enable_load_extension
        limited_sqlite3 = types.SimpleNamespace(sqlite_version_info=sqlite3.sqlite_version_info, Connection=object)
        monkeypatch.setattr(ds_module, "sqlite3", limited_sqlite3)
        with pytest.raises(RuntimeError, match="cannot load SQLite extensions"):
            SQLiteVecDocumentStore(db_path=tmp_path / "x.db")
        assert not (tmp_path / "x.db").exists()

    def test_path_accepts_str_and_pathlib(self, tmp_path: Path):
        SQLiteVecDocumentStore(db_path=str(tmp_path / "a.db")).close()
        SQLiteVecDocumentStore(db_path=tmp_path / "b.db").close()


class TestSchemaCompat:
    def test_reopen_with_same_config_works(self, tmp_path: Path):
        db = tmp_path / "x.db"
        s1 = SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
        s1.write_documents([_doc("d1")])
        s1.close()

        s2 = SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
        assert s2.count_documents() == 1
        s2.close()

    def test_reopen_with_different_dim_raises(self, tmp_path: Path):
        db = tmp_path / "x.db"
        SQLiteVecDocumentStore(db_path=db, embedding_dim=4).close()
        with pytest.raises(ValueError, match=r"embedding_dim=4.*embedding_dim=8"):
            SQLiteVecDocumentStore(db_path=db, embedding_dim=8)

    def test_failed_open_closes_the_connection(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        db = tmp_path / "x.db"
        SQLiteVecDocumentStore(db_path=db, embedding_dim=4).close()
        opened: list[sqlite3.Connection] = []
        real_connect = sqlite3.connect

        def recording_connect(*args, **kwargs):
            opened.append(real_connect(*args, **kwargs))
            return opened[-1]

        monkeypatch.setattr(sqlite3, "connect", recording_connect)
        with pytest.raises(ValueError, match="embedding_dim"):
            SQLiteVecDocumentStore(db_path=db, embedding_dim=8)
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            opened[0].execute("SELECT 1")

    def test_reopen_with_different_metric_raises(self, tmp_path: Path):
        db = tmp_path / "x.db"
        SQLiteVecDocumentStore(db_path=db, embedding_dim=4, distance_metric="cosine").close()
        with pytest.raises(ValueError, match=r"distance_metric='cosine'.*distance_metric='l2'"):
            SQLiteVecDocumentStore(db_path=db, embedding_dim=4, distance_metric="l2")

    def test_external_table_without_metric_is_treated_as_l2(self, tmp_path: Path):
        # vec0 defaults to L2 when distance_metric is omitted from the CREATE
        # statement, so an externally created table must be validated as L2.
        db = tmp_path / "ext.db"
        conn = sqlite3.connect(db)
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("CREATE VIRTUAL TABLE vec_items USING vec0(embedding FLOAT[4])")
        conn.commit()
        conn.close()

        with pytest.raises(ValueError, match=r"distance_metric='l2'.*distance_metric='cosine'"):
            SQLiteVecDocumentStore(db_path=db, embedding_dim=4, distance_metric="cosine")

        store = SQLiteVecDocumentStore(db_path=db, embedding_dim=4, distance_metric="l2")
        assert store.count_documents() == 0
        store.close()

    def test_reopen_supports_queries(self, tmp_path: Path):
        db = tmp_path / "x.db"
        s1 = SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
        s1.write_documents([_doc("a", embedding=[1.0, 0.0, 0.0, 0.0])])
        s1.close()

        s2 = SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
        result = s2._query_by_embedding([1.0, 0.0, 0.0, 0.0], top_k=1)
        assert [d.id for d in result] == ["a"]
        assert [d.id for d in s2.filter_documents()] == ["a"]
        s2.close()

    def test_double_close_is_noop(self, document_store: SQLiteVecDocumentStore):
        document_store.close()
        document_store.close()


class TestSharedFile:
    """Several connections on the same database file."""

    def test_opening_does_not_wait_for_a_writer(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ds_module, "_BUSY_TIMEOUT_SECONDS", 0.2)
        db = tmp_path / "x.db"
        store = SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
        store.write_documents([_doc("d1")])
        store.close()
        other = sqlite3.connect(db)
        other.execute("BEGIN IMMEDIATE")  # another connection is in the middle of a write
        try:
            store = SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
            assert store.count_documents() == 1
            store.close()
        finally:
            other.close()

    def test_waits_for_a_lock_held_by_another_connection(self, tmp_path: Path):
        db = tmp_path / "x.db"
        other = sqlite3.connect(db, check_same_thread=False)
        other.execute("BEGIN IMMEDIATE")  # write lock on a new, still empty file
        release = threading.Timer(0.2, other.commit)
        release.start()
        try:
            store = SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
            store.write_documents([_doc("d1")])
            assert store.count_documents() == 1
            store.close()
        finally:
            release.join()
            other.close()

    def test_gives_up_after_the_busy_timeout(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(ds_module, "_BUSY_TIMEOUT_SECONDS", 0.2)
        db = tmp_path / "x.db"
        other = sqlite3.connect(db)
        other.execute("BEGIN IMMEDIATE")
        opened: list[sqlite3.Connection] = []
        real_connect = sqlite3.connect

        def recording_connect(*args, **kwargs):
            opened.append(real_connect(*args, **kwargs))
            return opened[-1]

        monkeypatch.setattr(sqlite3, "connect", recording_connect)
        try:
            with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                SQLiteVecDocumentStore(db_path=db, embedding_dim=4)
        finally:
            other.close()
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            opened[0].execute("SELECT 1")

    def test_concurrent_first_open(self, tmp_path: Path):
        failures: list[str] = []
        for trial in range(30):
            db = tmp_path / f"x{trial}.db"
            barrier = threading.Barrier(8)

            def open_store(db: Path = db, barrier: threading.Barrier = barrier) -> None:
                barrier.wait()
                try:
                    SQLiteVecDocumentStore(db_path=db, embedding_dim=4).close()
                except Exception as e:
                    failures.append(f"{type(e).__name__}: {e}")

            threads = [threading.Thread(target=open_store) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert failures == []


class TestCount:
    def test_empty(self, document_store: SQLiteVecDocumentStore):
        assert document_store.count_documents() == 0

    def test_after_writes(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a"), _doc("b"), _doc("c")])
        assert document_store.count_documents() == 3


class TestWriteDocuments:
    def test_returns_number_written(self, document_store: SQLiteVecDocumentStore):
        assert document_store.write_documents([_doc("a"), _doc("b")]) == 2

    def test_empty_list_returns_zero(self, document_store: SQLiteVecDocumentStore):
        assert document_store.write_documents([]) == 0

    def test_overwrite_idempotent(self, document_store: SQLiteVecDocumentStore):
        docs = [_doc("a"), _doc("b")]
        document_store.write_documents(docs, policy=DuplicatePolicy.OVERWRITE)
        document_store.write_documents(docs, policy=DuplicatePolicy.OVERWRITE)
        assert document_store.count_documents() == 2

    def test_skip_existing(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")], policy=DuplicatePolicy.SKIP)
        # second write with same id and a different content: should be skipped (count unchanged, content unchanged)
        written = document_store.write_documents(
            [Document(id="a", content="updated", embedding=[0.9, 0.9, 0.9, 0.9])], policy=DuplicatePolicy.SKIP
        )
        assert written == 0
        assert document_store.count_documents() == 1
        result = document_store.filter_documents()
        assert result[0].content == "content of a"

    def test_fail_on_duplicate(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")], policy=DuplicatePolicy.FAIL)
        with pytest.raises(DuplicateDocumentError):
            document_store.write_documents([_doc("a")], policy=DuplicatePolicy.FAIL)

    def test_wrong_dim_raises(self, document_store: SQLiteVecDocumentStore):
        with pytest.raises(ValueError, match="!= store dim"):
            document_store.write_documents([Document(id="a", content="x", embedding=[0.1, 0.2])])

    def test_non_list_input_raises(self, document_store: SQLiteVecDocumentStore):
        with pytest.raises(ValueError, match="must be a list"):
            document_store.write_documents("not a list")  # type: ignore[arg-type]

    def test_list_of_non_documents_raises(self, document_store: SQLiteVecDocumentStore):
        with pytest.raises(ValueError, match="must be a list of Document"):
            document_store.write_documents(["not a doc"])  # type: ignore[list-item]

    @pytest.mark.parametrize(
        "dropped",
        [{"blob": ByteStream(b"data")}, {"sparse_embedding": SparseEmbedding(indices=[0], values=[1.0])}],
        ids=["blob", "sparse_embedding"],
    )
    def test_warns_when_blob_or_sparse_embedding_is_dropped(
        self, document_store: SQLiteVecDocumentStore, caplog: pytest.LogCaptureFixture, dropped: dict
    ):
        with caplog.at_level(logging.WARNING):
            document_store.write_documents([_doc("plain")])
            assert "does not store these fields" not in caplog.text
            document_store.write_documents([Document(id="a", content="x", **dropped)])
            assert "does not store these fields" in caplog.text

    def test_none_policy_raises_on_duplicate(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")], policy=DuplicatePolicy.NONE)
        with pytest.raises(DuplicateDocumentError):
            document_store.write_documents([_doc("a")], policy=DuplicatePolicy.NONE)

    def test_content_none_round_trip(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([Document(id="a", content=None, embedding=[0.1, 0.2, 0.3, 0.4])])
        result = document_store.filter_documents()
        assert result[0].content is None

    def test_meta_round_trip(self, document_store: SQLiteVecDocumentStore):
        meta = {"source": "wiki", "year": 2024, "tags": ["a", "b"]}
        document_store.write_documents([_doc("a", meta=meta)])
        result = document_store.filter_documents()
        assert result[0].meta == meta

    @pytest.mark.parametrize(
        "meta",
        [
            {"k": "한국어 테스트"},
            {"k": {"nested": {"deep": 1}}},
            {"k": True},
            {"k": ""},
            {"k": 9007199254740992},
            {"k": -1.5},
            {"k": 0},
        ],
    )
    def test_meta_round_trip_tricky_values(self, document_store: SQLiteVecDocumentStore, meta: dict):
        document_store.write_documents([_doc("a", meta=meta)])
        assert document_store.filter_documents()[0].meta == meta


class TestDocumentsWithoutEmbedding:
    def test_stored_and_returned_by_filter(self, document_store: SQLiteVecDocumentStore):
        assert document_store.write_documents([Document(id="a", content="x", meta={"k": 1})]) == 1
        assert document_store.count_documents() == 1
        doc = document_store.filter_documents()[0]
        assert (doc.id, doc.content, doc.meta, doc.embedding) == ("a", "x", {"k": 1}, None)

    def test_mixed_batch_excludes_only_missing_from_search(self, document_store: SQLiteVecDocumentStore):
        assert document_store.write_documents([_doc("with"), Document(id="without", content="x")]) == 2
        assert document_store.count_documents() == 2
        found = document_store._query_by_embedding([0.1, 0.2, 0.3, 0.4], top_k=5)
        assert [d.id for d in found] == ["with"]

    def test_wrong_dim_in_mixed_batch_writes_nothing(self, document_store: SQLiteVecDocumentStore):
        with pytest.raises(ValueError, match="!= store dim"):
            document_store.write_documents([Document(id="a", content="x"), _doc("b", embedding=[0.1, 0.2])])
        assert document_store.count_documents() == 0

    def test_overwrite_without_embedding_removes_vector(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")])
        document_store.write_documents([Document(id="a", content="new")], policy=DuplicatePolicy.OVERWRITE)
        assert document_store.filter_documents()[0].content == "new"
        assert document_store._query_by_embedding([0.1, 0.2, 0.3, 0.4], top_k=5) == []

    def test_overwrite_with_embedding_adds_vector(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([Document(id="a", content="x")])
        document_store.write_documents([_doc("a")], policy=DuplicatePolicy.OVERWRITE)
        found = document_store._query_by_embedding([0.1, 0.2, 0.3, 0.4], top_k=5)
        assert [d.id for d in found] == ["a"]

    def test_skip_keeps_existing_vector(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")])
        written = document_store.write_documents([Document(id="a", content="new")], policy=DuplicatePolicy.SKIP)
        assert written == 0
        found = document_store._query_by_embedding([0.1, 0.2, 0.3, 0.4], top_k=5)
        assert [d.id for d in found] == ["a"]

    def test_delete(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([Document(id="a", content="x"), _doc("b")])
        document_store.delete_documents(["a", "b"])
        assert document_store.count_documents() == 0


class TestReturnEmbedding:
    EMBEDDING = (0.5, 0.25, -0.5, 1.0)  # exactly representable in float32

    @pytest.fixture
    def store(self, tmp_path: Path) -> Iterator[SQLiteVecDocumentStore]:
        store = SQLiteVecDocumentStore(db_path=tmp_path / "r.db", embedding_dim=4, return_embedding=True)
        store.write_documents(
            [
                _doc("vec", embedding=list(self.EMBEDDING), meta={"k": 1}),
                Document(id="none", content="x", meta={"k": 2}),
            ]
        )
        yield store
        store.close()

    def test_off_by_default(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")])
        assert document_store.return_embedding is False
        assert document_store.filter_documents()[0].embedding is None
        assert document_store._query_by_embedding([0.1, 0.2, 0.3, 0.4], top_k=1)[0].embedding is None

    def test_filter_documents(self, store: SQLiteVecDocumentStore):
        docs = {d.id: d for d in store.filter_documents()}
        assert docs["vec"].embedding == list(self.EMBEDDING)
        assert docs["none"].embedding is None

    def test_filter_documents_with_predicate(self, store: SQLiteVecDocumentStore):
        docs = store.filter_documents({"field": "meta.k", "operator": "==", "value": 1})
        assert [d.embedding for d in docs] == [list(self.EMBEDDING)]

    def test_filter_on_id_and_content(self, store: SQLiteVecDocumentStore):
        by_id = store.filter_documents({"field": "id", "operator": "==", "value": "none"})
        by_content = store.filter_documents({"field": "content", "operator": "==", "value": "x"})
        assert [d.id for d in by_id] == ["none"]
        assert [d.id for d in by_content] == ["none"]

    def test_retrieval(self, store: SQLiteVecDocumentStore):
        found = store._query_by_embedding(list(self.EMBEDDING), top_k=5)
        assert [d.id for d in found] == ["vec"]
        assert found[0].embedding == list(self.EMBEDDING)
        assert found[0].score is not None

    def test_retrieval_with_filter(self, store: SQLiteVecDocumentStore):
        filters = {"field": "meta.k", "operator": "==", "value": 1}
        found = store._query_by_embedding(list(self.EMBEDDING), top_k=5, filters=filters)
        assert found[0].embedding == list(self.EMBEDDING)

    @pytest.mark.asyncio
    async def test_filter_documents_async(self, store: SQLiteVecDocumentStore):
        docs = {d.id: d for d in await store.filter_documents_async()}
        assert docs["vec"].embedding == list(self.EMBEDDING)

    def test_serialization_round_trip(self, store: SQLiteVecDocumentStore):
        data = store.to_dict()
        assert data["init_parameters"]["return_embedding"] is True
        restored = SQLiteVecDocumentStore.from_dict(data)
        assert restored.return_embedding is True
        restored.close()

    def test_from_dict_without_key_defaults_to_false(self, store: SQLiteVecDocumentStore):
        data = store.to_dict()
        del data["init_parameters"]["return_embedding"]
        restored = SQLiteVecDocumentStore.from_dict(data)
        assert restored.return_embedding is False
        restored.close()


class TestDeleteDocuments:
    def test_delete_subset(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a"), _doc("b"), _doc("c")])
        document_store.delete_documents(["a", "c"])
        ids = sorted(d.id for d in document_store.filter_documents())
        assert ids == ["b"]

    def test_delete_non_existing_is_noop(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")])
        document_store.delete_documents(["does-not-exist"])
        assert document_store.count_documents() == 1

    def test_delete_empty_list_is_noop(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")])
        document_store.delete_documents([])
        assert document_store.count_documents() == 1

    def test_delete_chunks_id_lists_beyond_param_limit(
        self, document_store: SQLiteVecDocumentStore, monkeypatch: pytest.MonkeyPatch
    ):
        """Id lists longer than the per-statement bind limit are chunked."""
        monkeypatch.setattr(ds_module, "_MAX_PARAMS_PER_STATEMENT", 2)
        document_store.write_documents([_doc(f"d{i}") for i in range(5)])
        document_store.delete_documents([f"d{i}" for i in range(5)])
        assert document_store.count_documents() == 0


class TestFilterDocuments:
    def test_no_filters_returns_all(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a"), _doc("b")])
        result = document_store.filter_documents()
        assert {d.id for d in result} == {"a", "b"}

    def test_empty_dict_returns_all(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a")])
        # an empty dict is treated as "no filter"
        result = document_store.filter_documents(filters={})
        assert len(result) == 1


class TestQueryByEmbedding:
    def test_top_k_ordering(self, document_store: SQLiteVecDocumentStore):
        # Three docs with increasing distance from query [1,0,0,0]
        document_store.write_documents(
            [
                _doc("near", embedding=[1.0, 0.0, 0.0, 0.0]),
                _doc("mid", embedding=[0.5, 0.5, 0.0, 0.0]),
                _doc("far", embedding=[0.0, 1.0, 0.0, 0.0]),
            ]
        )
        result = document_store._query_by_embedding([1.0, 0.0, 0.0, 0.0], top_k=3)
        assert [d.id for d in result] == ["near", "mid", "far"]
        assert all(d.score is not None for d in result)
        # closest first, so scores are non-increasing as we go down the list
        scores = [d.score for d in result]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.parametrize(
        ("metric", "expected_scores"),
        [
            ("cosine", [1.0, 0.0]),  # cosine similarity
            ("l2", [1.0, 1 / (1 + 2**0.5)]),  # 1 / (1 + distance)
            ("l1", [1.0, 1 / 3]),
        ],
    )
    def test_score_is_higher_for_closer_documents(self, tmp_path: Path, metric: str, expected_scores: list[float]):
        store = SQLiteVecDocumentStore(db_path=tmp_path / "m.db", embedding_dim=4, distance_metric=metric)
        store.write_documents(
            [
                _doc("near", embedding=[1.0, 0.0, 0.0, 0.0]),
                _doc("far", embedding=[0.0, 1.0, 0.0, 0.0]),
            ]
        )
        result = store._query_by_embedding([1.0, 0.0, 0.0, 0.0], top_k=2)
        assert [d.id for d in result] == ["near", "far"]
        assert [d.score for d in result] == pytest.approx(expected_scores)
        store.close()

    def test_top_k_cap(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc(f"d{i}", embedding=[float(i % 2), float(i), 0.0, 0.0]) for i in range(5)])
        result = document_store._query_by_embedding([0.0, 1.0, 0.0, 0.0], top_k=2)
        assert len(result) == 2

    def test_wrong_query_dim_raises(self, document_store: SQLiteVecDocumentStore):
        with pytest.raises(ValueError, match="query embedding dim"):
            document_store._query_by_embedding([0.1, 0.2], top_k=1)

    @pytest.mark.parametrize("bad_top_k", [0, -1])
    def test_invalid_top_k_raises(self, document_store: SQLiteVecDocumentStore, bad_top_k: int):
        # Guards the runtime path too: the retriever validates top_k at init
        # but `run(top_k=...)` overrides land here unchecked.
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            document_store._query_by_embedding([0.1, 0.2, 0.3, 0.4], top_k=bad_top_k)

    def test_zero_vector_returns_none_score(self, document_store: SQLiteVecDocumentStore):
        # Cosine distance is undefined against a zero vector; sqlite-vec reports
        # NULL distance and the store surfaces it as score=None.
        document_store.write_documents([_doc("z", embedding=[0.0, 0.0, 0.0, 0.0])])
        result = document_store._query_by_embedding([0.0, 0.0, 0.0, 0.0], top_k=1)
        assert len(result) == 1
        assert result[0].score is None

    def test_undefined_distance_sorts_last(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents(
            [
                _doc("zero", embedding=[0.0, 0.0, 0.0, 0.0]),
                _doc("near", embedding=[1.0, 0.0, 0.0, 0.0]),
                _doc("far", embedding=[0.0, 1.0, 0.0, 0.0]),
            ]
        )
        result = document_store._query_by_embedding([1.0, 0.0, 0.0, 0.0], top_k=3)
        assert [d.id for d in result] == ["near", "far", "zero"]
        assert result[-1].score is None


class TestSerialization:
    def test_to_dict_uses_upstream_qualified_path(self, tmp_path: Path):
        store = SQLiteVecDocumentStore(db_path=tmp_path / "x.db", embedding_dim=384, distance_metric="l2")
        d = store.to_dict()
        assert d["type"] == "haystack_integrations.document_stores.sqlite_vec.document_store.SQLiteVecDocumentStore"
        assert d["init_parameters"]["db_path"] == str(tmp_path / "x.db")
        assert d["init_parameters"]["embedding_dim"] == 384
        assert d["init_parameters"]["distance_metric"] == "l2"
        store.close()

    def test_round_trip_preserves_state(self, document_store: SQLiteVecDocumentStore):
        document_store.write_documents([_doc("a"), _doc("b")])
        d = document_store.to_dict()
        document_store.close()

        restored = SQLiteVecDocumentStore.from_dict(d)
        assert restored.count_documents() == 2
        assert restored.embedding_dim == document_store.embedding_dim
        assert restored.distance_metric == document_store.distance_metric
        restored.close()
