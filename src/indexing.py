"""Tahap 2 - Inverted index: term -> postings list {doc_id: tf}."""
import json
from collections import Counter

from .preprocessing import ROOT, build_dataset

INDEX_JSON = ROOT / "index" / "inverted_index.json"


class InvertedIndex:
    def __init__(self, postings, doc_len):
        self.postings = postings                 # {term: {doc_id: tf}}
        self.doc_len = doc_len                   # {doc_id: jumlah token}
        self.N = len(doc_len)
        self.avgdl = sum(doc_len.values()) / self.N if self.N else 0.0

    @classmethod
    def build(cls, tokenized_docs):
        """tokenized_docs: {doc_id: [term, ...]}"""
        postings, doc_len = {}, {}
        for doc_id, tokens in tokenized_docs.items():
            doc_len[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                postings.setdefault(term, {})[doc_id] = tf
        return cls(dict(sorted(postings.items())), doc_len)

    def df(self, term):
        """Document frequency = panjang postings list."""
        return len(self.postings.get(term, {}))

    def candidates(self, terms):
        """Gabungan (OR) postings list term query; dokumen lain tidak disentuh."""
        docs = set()
        for t in terms:
            docs.update(self.postings.get(t, {}))
        return docs

    def save(self, path=INDEX_JSON):
        data = {"N": self.N, "avgdl": self.avgdl, "doc_len": self.doc_len,
                "index": {t: {"df": len(p), "postings": p} for t, p in self.postings.items()}}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path=INDEX_JSON):
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls({t: e["postings"] for t, e in data["index"].items()}, data["doc_len"])


if __name__ == "__main__":
    df, report = build_dataset()
    idx = InvertedIndex.build({d: t.split() for d, t in zip(df["doc_id"], df["tokens"])})
    idx.save()
    print("Prapemrosesan:", report)
    print(f"N = {idx.N}, term unik = {len(idx.postings)}, avgdl = {idx.avgdl:.2f}")
