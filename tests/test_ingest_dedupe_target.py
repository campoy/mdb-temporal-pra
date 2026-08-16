# ABOUTME: Tests that the stage-1 dedupe check honours the target collection.
# Verifies fetch_and_stage_chunks looks where index_document writes, not always the default.

from __future__ import annotations

import pytest

from pipeline.activities import ingest
from pipeline.extractors.base import RawChunk
from pipeline.models import S3Ref, doc_id_for_uri, sha256_hex

BODY = b"# Title\n\npara one\n\npara two\n\npara three\n\npara four\n\npara five\n"
N_CHUNKS = 5


# --- fakes (no live Mongo/S3/Voyage; mirrors the FakeClient style in test_handle_s3_event) ---


def _matches(doc: dict, query: dict) -> bool:
    return all(doc.get(key) == value for key, value in query.items())


class FakeCollection:
    """Minimal in-memory stand-in for a pymongo Collection."""

    def __init__(self, docs: list[dict] | None = None) -> None:
        self.docs: list[dict] = list(docs or [])

    def find_one(self, query: dict, projection: dict | None = None) -> dict | None:
        return next((d for d in self.docs if _matches(d, query)), None)

    def insert_many(self, docs: list[dict]) -> None:
        self.docs.extend(dict(d) for d in docs)

    def delete_many(self, query: dict) -> None:
        self.docs = [d for d in self.docs if not _matches(d, query)]


class FakeExtractor:
    name = "fake"

    def chunk(self, body: bytes) -> list[RawChunk]:
        return [RawChunk(ordinal=i, text=f"chunk text {i}", meta={}) for i in range(N_CHUNKS)]


@pytest.fixture
def ref() -> S3Ref:
    return S3Ref.make("bucket", "docs/a.md", content_type="text/markdown")


# --- the test ---


def test_dedupe_check_consults_the_target_collection(monkeypatch, ref):
    """The stage-1 short-circuit must look in the collection stage 3 actually writes to."""
    default_coll, green_coll = FakeCollection(), FakeCollection()
    staging = FakeCollection()
    doc_id, doc_hash = doc_id_for_uri(ref.s3_uri), sha256_hex(BODY)

    # Fully indexed in the *green* collection; the default collection is empty.
    green_coll.insert_many([
        {"doc_id": doc_id, "chunk_id": f"{doc_id}:{i}", "ordinal": i, "doc_content_hash": doc_hash}
        for i in range(N_CHUNKS)
    ])

    class FakeBody:
        def read(self) -> bytes:
            return BODY

    monkeypatch.setattr(
        ingest, "s3_client", lambda: type("S3", (), {"get_object": staticmethod(lambda **_: {"Body": FakeBody()})})()
    )
    monkeypatch.setattr(
        ingest, "knowledge_collection", lambda name=None: green_coll if name == "knowledge_green" else default_coll
    )
    monkeypatch.setattr(ingest, "_staging", lambda: staging)
    monkeypatch.setattr(ingest, "get_extractor", lambda key, ct: FakeExtractor())

    result = ingest.fetch_and_stage_chunks(ref, "knowledge_green")

    assert result["status"] == "unchanged", (
        "stage 1 ignored target_collection and checked the default collection, "
        "so an already-indexed doc is re-embedded on every run"
    )
