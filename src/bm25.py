"""Tahap 5 - BM25.

idf  = ln(1 + (N - df + 0.5) / (df + 0.5))
skor = jumlah idf * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avgdl))
"""
import math


class BM25:
    def __init__(self, index, k1=1.2, b=0.75):
        self.index, self.k1, self.b = index, k1, b

    def idf(self, term):
        df = self.index.df(term)
        return math.log(1 + (self.index.N - df + 0.5) / (df + 0.5)) if df else 0.0

    def tf_component(self, tf, doc_len):
        """TF yang jenuh (maksimum k1+1) dan dinormalisasi panjang dokumen."""
        norm = 1 - self.b + self.b * doc_len / self.index.avgdl
        return tf * (self.k1 + 1) / (tf + self.k1 * norm)

    def term_score(self, term, doc_id):
        tf = self.index.postings.get(term, {}).get(doc_id, 0)
        return self.idf(term) * self.tf_component(tf, self.index.doc_len[doc_id])

    def scores(self, terms):
        return {d: sum(self.term_score(t, d) for t in terms)
                for d in self.index.candidates(terms)}
