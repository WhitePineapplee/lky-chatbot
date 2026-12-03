from lkybot.text import chunk_text, clean_text, doc_date, title_block

NAS_SAMPLE = """1.
lky\\1965\\lky1214a.doc
SPEECH MADE BY THE PRIME MINISTER, MR. LEE KUAN YEW, ON 14TH DECEMBER 1965.

The Prime Minister: Mr. Speaker, Sir, small countries have to be
nimble. There
2.
lky\\1965\\lky1214a.doc
have been federations like the Central African Federation which broke up.

We must be realistic about our position."""


def test_clean_removes_page_furniture_and_joins_across_pages():
    text = clean_text(NAS_SAMPLE)
    assert "lky\\1965" not in text and "\n1." not in text
    assert "small countries have to be nimble. There have been federations" in text
    assert text.endswith("We must be realistic about our position.")


def test_doc_date():
    assert doc_date("lky19651214a") == "1965-12-14"
    assert doc_date("LKY19920104_0001") == "1992-01-04"
    assert doc_date("lky19500000") == "1950"
    assert doc_date("unknown") is None


def test_title_block_detects_capitalised_heading():
    assert title_block(clean_text(NAS_SAMPLE)).startswith("SPEECH MADE BY THE PRIME MINISTER")
    assert title_block("Normal sentence first.\n\nMore.") == ""


def test_chunks_respect_size_and_overlap():
    paras = [" ".join(f"w{p}_{i}" for i in range(90)) + "." for p in range(8)]
    chunks = chunk_text("\n\n".join(paras), target_words=220, overlap_words=40)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 220 + 45 for c in chunks)
    assert chunks[1].startswith("… ")  # overlap carried over from the previous chunk
    long_para = " ".join(f"Sentence number {i} is here." for i in range(200))
    assert all(len(c.split()) <= 265 for c in chunk_text(long_para, target_words=220))
