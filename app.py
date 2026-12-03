from __future__ import annotations

import streamlit as st

from lkybot import load_bot
from lkybot.config import Settings
from lkybot.gemini import GeminiError
from lkybot.ingest import build

st.set_page_config(page_title="What Would Lee Kuan Yew Do?", page_icon="🇸🇬", layout="centered")

EXAMPLES = [
    "How did Singapore deal with corruption?",
    "Why did you push so hard for bilingualism?",
    "What should a small country do when big powers compete?",
    "What advice would you give a young graduate today?",
    "Bagaimana seharusnya negara kecil bersikap terhadap negara besar?",
]


@st.cache_resource(show_spinner=False)
def get_bot():
    settings = Settings()
    if not settings.api_key:
        st.error("GEMINI_API_KEY is not set. Add it to `.env` (local) or to the app's Secrets (Streamlit Cloud).")
        st.stop()
    if not settings.chunks_path.exists():
        # First start on a fresh machine (e.g. Streamlit Cloud): build the knowledge base from the archive.
        # Locally, build it with `python -m lkybot.ingest --embed` instead (resumable, paced for the free tier).
        with st.status("Building the knowledge base from the National Archives of Singapore (first start only)…",
                       expanded=True) as status:
            try:
                build(settings, embed=True, log=st.write)
            except GeminiError as err:
                st.warning(f"Embeddings could not be built ({err.message[:120]}). Using keyword search only.")
                if not settings.chunks_path.exists():
                    build(settings, embed=False, log=st.write)
            status.update(label="Knowledge base ready", state="complete")
    return load_bot(settings)


def show_sources(answer) -> None:
    sources = answer.cited_sources() or [(n, h.chunk) for n, h in enumerate(answer.hits, 1)]
    label = "Sources cited" if answer.cited else "Retrieved passages (none cited)"
    with st.expander(f"{label} · {answer.retrieval_mode} retrieval · {answer.model} · {answer.seconds}s"):
        for n, chunk in sources:
            excerpt = chunk["text"][:320].rsplit(" ", 1)[0] + "…"
            st.markdown(f"**[{n}] {chunk['label']}**, {chunk['date']} · [NAS transcript]({chunk['url']})")
            st.caption(excerpt)
    for flag in answer.flags:
        st.warning(f"Check: {flag}", icon="⚠️")


# ------------------------------------------------------------------ layout
st.title("What Would Lee Kuan Yew Do?")
st.caption("An AI simulation that answers in Lee Kuan Yew's voice, grounded in his speeches held by the "
           "National Archives of Singapore. It is not Lee Kuan Yew, and it can be wrong: check the cited sources.")

bot = get_bot()

with st.sidebar:
    st.subheader("About")
    docs = len({c['doc_id'] for c in bot.retriever.chunks})
    years = sorted(c["date"][:4] for c in bot.retriever.chunks if c.get("date"))
    span = f", {years[0]}–{years[-1]}" if years else ""
    st.write(f"Knowledge base: **{docs} speeches**, {len(bot.retriever.chunks)} passages{span}.")
    if bot.retriever.embeddings is None:
        st.info("Keyword search only (no embeddings yet). Questions in other languages than English work "
                "better after `python -m lkybot.ingest --embed-only`.")
    st.write("Every answer cites the speeches it used. Quotations that cannot be found word for word in the "
             "sources are flagged.")
    st.subheader("Try asking")
    for q in EXAMPLES:
        if st.button(q):
            st.session_state.pending = q
    if st.button("Clear conversation", type="secondary"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🇸🇬" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if msg.get("answer"):
            show_sources(msg["answer"])

question = st.chat_input("Ask Mr Lee about life, geopolitics, history…") or st.session_state.pop("pending", None)
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🇸🇬"):
        with st.spinner("Looking through the speeches…"):
            try:
                answer = bot.ask(question, history)
            except GeminiError as err:
                st.error("The language model is unavailable right now (free-tier limit or overload). "
                         f"Please try again in a minute. Details: {err.message[:160]}")
                st.stop()
        st.markdown(answer.text)
        show_sources(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer.text, "answer": answer})
