"""UI Streamlit untuk PajakKita."""

from __future__ import annotations

import streamlit as st

from chain import ask

st.set_page_config(
    page_title="PajakKita — Asisten Pajak UMKM",
    page_icon="🧾",
    layout="wide",
)

st.title("🧾 PajakKita — Asisten Pajak UMKM")
st.caption(
    "Jawaban disusun dari dokumen resmi (PP 55/2022, PP 20/2026, PMK 164/2023) "
    "dengan sitasi pasal. Bukan nasihat pajak resmi."
)

with st.sidebar:
    st.header("Tentang PajakKita")
    st.write(
        "Chatbot RAG untuk pertanyaan PPh final UMKM 0,5%. "
        "Sistem mencari pasal yang relevan dulu, lalu menjawab hanya dari pasal tersebut."
    )
    st.subheader("Contoh pertanyaan")
    st.markdown(
        "- Berapa tarif PPh final UMKM?\n"
        "- Omzet saya Rp600 juta setahun, berapa pajaknya?\n"
        "- Apakah CV yang baru terdaftar masih bisa pakai PPh final 0,5%?\n"
        "- Apakah omzet dari luar negeri dihitung dalam batas Rp4,8 miliar?"
    )
    st.warning(
        "Aturan pajak bisa berubah. Selalu cek ke DJP/KPP untuk keputusan resmi."
    )

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Tulis pertanyaan tentang pajak UMKM..."):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Mencari di dokumen resmi..."):
            try:
                hasil = ask(prompt)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Maaf, terjadi kesalahan saat memproses: {exc}")
                st.stop()

        st.markdown(hasil["answer"])
        with st.expander("Sumber dokumen yang diambil"):
            for doc in hasil["docs"]:
                m = doc.metadata
                st.markdown(
                    f"**{m.get('doc_label')} {m.get('pasal_label')}** — "
                    f"skor {float(m.get('score', 0.0)):.3f}"
                )
                st.code(doc.page_content[:900], language=None)

    st.session_state["messages"].append(
        {"role": "assistant", "content": hasil["answer"]}
    )
