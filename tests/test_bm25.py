from lkybot.bm25 import BM25, tokenize


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The communists were governing") == ["communist", "govern"]


def test_bm25_ranks_relevant_document_first():
    docs = ["We fought corruption with strict laws and clean ministers.",
            "Bilingualism keeps us connected to our roots and the world.",
            "ASEAN gives small nations a collective voice."]
    bm25 = BM25(docs)
    assert bm25.top("How did you fight corruption?", 3)[0][0] == 0
    assert bm25.top("bilingual policy", 3)[0][0] == 1
    assert bm25.top("quantum physics", 3) == []
