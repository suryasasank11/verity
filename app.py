# app.py  — run with:  streamlit run app.py
import streamlit as st
import requests

API = "http://localhost:8001"   # your running Verity API

st.set_page_config(page_title="Verity", page_icon="📄")
st.title("📄 Verity — ask your documents")

# --- sidebar: upload ---
with st.sidebar:
    st.header("Upload a document")
    file = st.file_uploader("PDF, Markdown, or text", type=["pdf", "md", "txt"])
    if file and st.button("Ingest"):
        with st.spinner("Ingesting..."):
            resp = requests.post(
                f"{API}/upload",
                files={"file": (file.name, file.getvalue(), file.type)},
            )
        if resp.ok:
            data = resp.json()
            st.success(f"Added {data['chunks']} chunks. Total: {data['total_chunks']}")
        else:
            st.error(f"Upload failed: {resp.text}")

    # show how many chunks are indexed
    health = requests.get(f"{API}/health").json()
    st.caption(f"{health['chunks']} chunks indexed")

# --- main: chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# replay history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# input box
if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            resp = requests.post(f"{API}/query", json={"query": question})

        if resp.ok:
            data = resp.json()
            answer = data["answer"]
            st.markdown(answer)

            # timing + cost line
            t, u = data["timings"], data["usage"]
            st.caption(f"⚡ {t['total_ms']:.0f}ms  ·  {u['total_tokens']} tokens  ·  ${u['cost_usd']:.5f}")

            # --- VERIFIED CITATIONS (the grounding proof) ---
            if data.get("citations"):
                st.markdown("##### ✅ Verified citations")
                for c in data["citations"]:
                    with st.container(border=True):
                        st.markdown(f"**📄 {c['source']}**")
                        st.caption(f"chunk id: `{c['chunk_id']}`")
                        st.markdown(f"> *\"{c['quote']}\"*")
            else:
                st.warning("No verified citations — the answer may not be grounded in the sources.")

            # --- ALL RETRIEVED CHUNKS (the full retrieval detail) ---
            if data.get("contexts"):
                with st.expander(f"🔍 {len(data['contexts'])} chunks retrieved (with scores)"):
                    for ctx in data["contexts"]:
                        st.markdown(
                            f"**{ctx['source']}**  ·  `{ctx['retriever']}`  ·  score `{ctx['score']:.3f}`"
                        )
                        st.caption(f"chunk id: `{ctx['chunk_id']}`")
                        st.text(ctx["text"][:250] + ("..." if len(ctx["text"]) > 250 else ""))
                        st.divider()

            st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            st.error(f"Query failed: {resp.text}")