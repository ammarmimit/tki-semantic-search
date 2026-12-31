"""Prototipe Semantic Search. Jalankan: streamlit run app.py"""
import html

import streamlit as st

from src.search_engine import METHODS, SearchEngine
from src.semantic import MODEL_NAME

st.set_page_config(page_title="Pencarian Semantik Kesehatan", page_icon="🔎")


@st.cache_resource(show_spinner="Memuat model embedding, tunggu sebentar...")
def load_engine():
    return SearchEngine()


engine = load_engine()

st.title("Pencarian Semantik Kesehatan")
st.caption(f"{len(engine.docs)} artikel kesehatan dari Wikipedia bahasa Indonesia (CC BY-SA 4.0) · Kelompok 21")

with st.form("cari"):
    query = st.text_input("Query", placeholder="contoh: obat nyeri dada")
    method = st.radio("Metode", list(METHODS), format_func=METHODS.get, horizontal=True)
    k = st.select_slider("Jumlah hasil (Top-K)", [5, 10, 15, 20], value=5)
    submitted = st.form_submit_button("Cari", type="primary")

SCORE = {"semantic": "kemiripan (cosine)", "hybrid": "skor RRF", "bm25": "skor BM25", "tfidf": "kemiripan (cosine TF-IDF)"}

if submitted:
    if not query.strip():
        st.warning("Masukkan query terlebih dahulu.")
        st.stop()
    results = engine.search(query, method, k)
    if not results:
        st.info(f"Tidak ada dokumen yang memuat kata pada \"{query}\". Coba metode Semantic Search.")
        st.stop()
    st.write(f"**{len(results)}** hasil teratas dengan **{METHODS[method]}**")
    info = engine.explain(query, [d for d, _ in results])
    for rank, (doc_id, score) in enumerate(results, 1):
        doc, why = engine.docs[doc_id], info[doc_id]
        words = why["passage"].split()
        text = " ".join(words[:70]) + (" ..." if len(words) > 70 else "")
        text = html.escape(engine.highlight(text, query)).replace("&lt;&lt;", "<b>").replace("&gt;&gt;", "</b>")
        url = html.escape(doc["url"])
        lex = f"#{why['rank_bm25']}" if why["rank_bm25"] else "tidak ada kata yang cocok"
        st.html(f'<div style="margin-bottom:.5rem">'
                f'<div style="font-size:1.1rem;font-weight:600">{rank}. <a href="{url}" target="_blank" '
                f'style="color:#2f7fd6;text-decoration:none">{html.escape(doc["title"])}</a></div>'
                f'<div style="font-size:.85rem;opacity:.75">{doc_id} · {SCORE[method]} {score:.4f} · '
                f'peringkat Semantic #{why["rank_semantic"]} · peringkat BM25: {lex}</div>'
                f'<div>{text}</div></div>')
    st.caption("Teks di atas adalah potongan artikel yang vektornya paling dekat dengan query. "
               "Kata yang sama dengan query ditebalkan.")

with st.expander("Cara kerja"):
    st.write(f"Query diubah menjadi vektor 384 dimensi dengan model `{MODEL_NAME}`, lalu dibandingkan dengan "
             f"vektor {len(engine.semantic.chunks)} potongan artikel memakai cosine similarity. Skor artikel diambil "
             "dari potongan terbaiknya. Hybrid menggabungkan peringkat BM25 dan Semantic dengan Reciprocal Rank "
             "Fusion. Sistem menghitung kedekatan vektor, bukan memahami makna seperti manusia, dan bukan pengganti "
             "saran dokter.")
