import numpy as np

from lkybot.retriever import Retriever, rrf

CHUNKS = [
    {"chunk_id": "a#0", "doc_id": "a", "label": "Corruption", "text": "We fought corruption with strict laws."},
    {"chunk_id": "a#1", "doc_id": "a", "label": "Corruption", "text": "Ministers must be clean and well paid corruption."},
    {"chunk_id": "a#2", "doc_id": "a", "label": "Corruption", "text": "Corruption destroys trust in government."},
    {"chunk_id": "b#0", "doc_id": "b", "label": "ASEAN", "text": "ASEAN gives small nations a collective voice."},
    {"chunk_id": "c#0", "doc_id": "c", "label": "Bilingualism", "text": "English and the mother tongue, both."},
]
# fake 3-d embeddings: dim0 = corruption, dim1 = regional cooperation, dim2 = language
EMB = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [2, 1, 4]])
    assert max(fused, key=fused.get) in (1, 2) and fused[4] < fused[1]


def test_dense_finds_cross_lingual_query_that_bm25_misses():
    r = Retriever(CHUNKS, EMB, embed_query=lambda q: [0, 1, 0])  # "pentingnya kerja sama regional"
    hits = r.search("Apa pentingnya kerja sama regional?", k=2)
    assert hits[0].chunk["doc_id"] == "b" and r.last_mode == "hybrid"


def test_max_chunks_per_document_gives_breadth():
    r = Retriever(CHUNKS, EMB, embed_query=lambda q: [1, 0.2, 0.1])
    docs = [h.chunk["doc_id"] for h in r.search("corruption", k=4, max_per_doc=2)]
    assert docs.count("a") == 2 and len(set(docs)) >= 2


def test_falls_back_to_bm25_when_embedding_fails():
    def broken(q):
        raise RuntimeError("quota")
    r = Retriever(CHUNKS, EMB, embed_query=broken)
    hits = r.search("corruption laws", k=2)
    assert r.last_mode == "bm25" and hits[0].chunk["doc_id"] == "a"
