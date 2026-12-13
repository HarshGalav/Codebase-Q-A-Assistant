"""Streamlit demo UI. Talks to the API only (CODEQA_API_URL), so it holds no pipeline state.

Run: streamlit run ui/app.py
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
import streamlit as st

API = os.environ.get("CODEQA_API_URL", "http://localhost:8000")
EXT_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".md": "markdown",
    ".json": "json",
    ".yml": "yaml",
    ".yaml": "yaml",
}
EXAMPLES = {
    "pallets__flask": [
        "Where is the session cookie signed?",
        "What happens when a view raises an exception?",
    ],
    "encode__httpx": ["How are redirects followed?", "Where are request timeouts enforced?"],
    "expressjs__express": [
        "How does res.json set the Content-Type?",
        "Where is the ETag generated?",
    ],
}

st.set_page_config(page_title="Codebase Q&A", page_icon="🔎", layout="wide")


def api(method: str, path: str, **kw: Any) -> Any:
    r = httpx.request(method, f"{API}{path}", timeout=kw.pop("timeout", 30), **kw)
    if r.status_code >= 400:
        detail = (
            r.json().get("detail", r.text)
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text
        )
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r.json()


def numbered(code: str, start: int) -> str:
    width = len(str(start + code.count("\n")))
    return "\n".join(f"{start + i:>{width}}  {line}" for i, line in enumerate(code.split("\n")))


def language(path: str) -> str:
    return next((v for k, v in EXT_LANG.items() if path.endswith(k)), "text")


def render_answer(a: dict[str, Any]) -> None:
    if a["gated"]:
        st.warning(a["answer"])
        return
    if not a["answerable"]:
        st.info("**Not found in the indexed code.** " + a["answer"])
    else:
        st.markdown(a["answer"])
    if a["unknown_identifiers"]:
        names = ", ".join(f"`{n}`" for n in a["unknown_identifiers"])
        st.error(f"These names do not exist in the repository: {names}")
    for i, claim in enumerate(a["claims"], start=1):
        badge = "✅ verified" if claim["verified"] else "⚠️ unverified"
        st.markdown(f"**{i}.** {claim['text']}  \n<small>{badge}</small>", unsafe_allow_html=True)
        for c in claim["citations"]:
            with st.expander(f"📄 {c['path']}:{c['start']}-{c['end']}"):
                st.code(numbered(c["code"], c["start"]), language=language(c["path"]))
    t = a["timings"]
    st.caption(
        f"retrieval {t.get('retrieve_s', 0):.2f}s · generation {t.get('generate_s', 0):.1f}s"
    )


# -- sidebar: repositories ---------------------------------------------------------------
with st.sidebar:
    st.header("Repository")
    try:
        health = api("GET", "/health")
        if not health["ok"]:
            st.error(f"Ollama: {health['ollama']}. Missing models: {health['missing_models']}")
    except (httpx.HTTPError, RuntimeError) as e:
        st.error(f"API not reachable at {API}: {e}")
        st.stop()

    with st.form("add"):
        spec = st.text_input("GitHub repository", placeholder="owner/name or URL")
        if st.form_submit_button("Index") and spec:
            try:
                api("POST", "/repos", json={"repo": spec})
            except RuntimeError as e:
                st.error(str(e))

    repos = api("GET", "/repos")
    ready = [r for r in repos if r["status"] == "ready"]
    for r in repos:
        if r["status"] == "ready":
            st.caption(f"✅ {r['repo']} · {r['n_chunks']} chunks")
        elif r["status"] == "error":
            st.caption(f"❌ {r['repo']}: {r['error']}")
        else:
            st.caption(f"⏳ {r['repo']}: {r['status']}")
            st.progress(r["progress"])
    if any(r["status"] in ("queued", "cloning", "indexing") for r in repos):
        time.sleep(2)
        st.rerun()

    repo_id = st.selectbox(
        "Ask about", [r["id"] for r in ready], format_func=lambda i: i.replace("__", "/")
    )

# -- main: chat ------------------------------------------------------------------------
st.title("🔎 Codebase Q&A")
st.caption("Answers come only from the indexed code. Every claim cites the lines it is based on.")
if not repo_id:
    st.info("Index a repository in the sidebar to start.")
    st.stop()

history: dict[str, list[tuple[str, dict[str, Any]]]] = st.session_state.setdefault("history", {})
for question, answer in history.get(repo_id, []):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        render_answer(answer)

examples = EXAMPLES.get(repo_id, [])
clicked = None
if examples and not history.get(repo_id):
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples, strict=True):
        if col.button(ex):
            clicked = ex

question = st.chat_input("Ask a question about the code") or clicked
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching the code and writing an answer..."):
        try:
            answer = api("POST", f"/repos/{repo_id}/ask", json={"question": question}, timeout=300)
        except (httpx.HTTPError, RuntimeError) as e:
            st.error(str(e))
            st.stop()
        render_answer(answer)
    history.setdefault(repo_id, []).append((question, answer))
