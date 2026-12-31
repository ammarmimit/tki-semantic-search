"""Tahap 3 dan 4 - TF-IDF, Vector Space Model, dan cosine similarity.

tf = count(term, d) / panjang(d);  idf = ln(N / df);  w = tf * idf
cos(q, d) = (q . d) / (|q| |d|)
"""
import math
from collections import Counter


class TfidfCosine:
    def __init__(self, index):
        self.index = index
        self.idf = {t: math.log(index.N / len(p)) for t, p in index.postings.items()}
        # norm tiap dokumen dihitung sekali dari seluruh term-nya
        sq = dict.fromkeys(index.doc_len, 0.0)
        for t, posting in index.postings.items():
            for d, tf in posting.items():
                sq[d] += self.weight(t, tf, index.doc_len[d]) ** 2
        self.norm = {d: math.sqrt(s) for d, s in sq.items()}

    def weight(self, term, count, length):
        return count / length * self.idf[term]

    def query_vector(self, terms):
        """Vektor query; term yang tidak ada di koleksi diabaikan."""
        return {t: self.weight(t, c, len(terms))
                for t, c in Counter(terms).items() if t in self.idf}

    def doc_vector(self, doc_id):
        n = self.index.doc_len[doc_id]
        return {t: self.weight(t, p[doc_id], n)
                for t, p in self.index.postings.items() if doc_id in p}

    def scores(self, terms):
        q = self.query_vector(terms)
        q_norm = math.sqrt(sum(w * w for w in q.values()))
        out = {}
        for d in self.index.candidates(q):
            n = self.index.doc_len[d]
            dot = sum(w * self.weight(t, self.index.postings[t].get(d, 0), n) for t, w in q.items())
            out[d] = dot / (q_norm * self.norm[d]) if q_norm and self.norm[d] else 0.0
        return out
