"""Mesin pencari Tugas 3: TF-IDF + cosine, BM25, Semantic Search, dan Hybrid (RRF).

    engine = SearchEngine()
    engine.search("obat nyeri dada", method="hybrid", k=5)   # [(doc_id, skor), ...]
"""
import re

import numpy as np
import pandas as pd

from .bm25 import BM25
from .indexing import InvertedIndex
from .preprocessing import CLEAN_CSV, ROOT, preprocess
from .semantic import SemanticSearch, make_chunks, rrf
from .tfidf_retrieval import TfidfCosine

METHODS = {"semantic": "Semantic Search", "hybrid": "Hybrid (BM25 + Semantic)",
           "bm25": "BM25", "tfidf": "TF-IDF + Cosine"}
EMB_FILE = ROOT / "index" / "embeddings_e5.npy"


class SearchEngine:
    def __init__(self, model=None):
        self.docs = (pd.read_csv(CLEAN_CSV, dtype=str)
                     .set_index("doc_id")[["title", "url", "content"]].to_dict("index"))
        self.index = InvertedIndex.load()
        self.lexical = {"bm25": BM25(self.index), "tfidf": TfidfCosine(self.index)}
        if model is None:
            from .onnx_encoder import OnnxE5
            model = OnnxE5()
        self.semantic = SemanticSearch(model, make_chunks(self.docs), np.load(EMB_FILE))

    def _lexical_rank(self, query, method):
        scores = self.lexical[method].scores(preprocess(query))
        ranked = sorted(scores.items(), key=lambda x: (-x[1], int(x[0][1:])))
        return [(d, s) for d, s in ranked if s > 0]

    def search(self, query, method="semantic", k=10):
        """Daftar (doc_id, skor) menurun, sebanyak k."""
        if method not in METHODS:
            raise ValueError(f"method harus salah satu dari {list(METHODS)}")
        if not query.strip():
            return []
        if method in self.lexical:
            return self._lexical_rank(query, method)[:k]
        sem = [(d, s) for d, s, _ in self.semantic.rank(query)]
        if method == "semantic":
            return sem[:k]
        bm25 = [d for d, _ in self._lexical_rank(query, "bm25")]
        return rrf([bm25, [d for d, _ in sem]])[:k]

    def explain(self, query, doc_ids):
        """Potongan teks paling mirip tiap dokumen dan peringkatnya di BM25 dan Semantic."""
        sem = {d: (r, s, i) for r, (d, s, i) in enumerate(self.semantic.rank(query), 1)}
        lex = {d: r for r, (d, _) in enumerate(self._lexical_rank(query, "bm25"), 1)}
        return {d: {"passage": self.semantic.chunks[sem[d][2]][1], "cosine": sem[d][1],
                    "rank_semantic": sem[d][0], "rank_bm25": lex.get(d)} for d in doc_ids}

    @staticmethod
    def highlight(text, query):
        """Apit kata yang cocok dengan term query memakai <<...>>."""
        terms = set(preprocess(query))
        return " ".join(re.sub(r"^(\W*)(.*?)(\W*)$", r"\1<<\2>>\3", w)
                        if set(preprocess(w)) & terms else w for w in text.split())
