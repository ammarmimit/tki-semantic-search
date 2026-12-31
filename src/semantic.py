"""Semantic Search: dokumen dipecah menjadi potongan, di-embed, lalu dibandingkan dengan query.

Skor dokumen = cosine similarity potongan terbaiknya. Karena embedding sudah
dinormalisasi (panjang vektor 1), cosine similarity sama dengan dot product.
"""
import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"
CHUNK_WORDS, OVERLAP = 200, 40


def chunk_words(text, size=CHUNK_WORDS, overlap=OVERLAP):
    """Pecah teks menjadi potongan `size` kata yang tumpang tindih `overlap` kata."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]


def make_chunks(docs):
    """docs: {doc_id: {title, content}} -> daftar (doc_id, teks potongan)."""
    return [(d, c) for d, v in docs.items() for c in chunk_words(v["content"])]


def embed_passages(model, chunks, docs):
    """Judul disertakan di tiap potongan agar potongan tetap punya konteks topik."""
    texts = [f"passage: {docs[d]['title']}. {c}" for d, c in chunks]
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)


class SemanticSearch:
    def __init__(self, model, chunks, embeddings):
        self.model, self.chunks = model, chunks
        self.emb = np.asarray(embeddings, dtype=np.float32)

    def rank(self, query):
        """Semua dokumen terurut: [(doc_id, skor, indeks potongan terbaik), ...]."""
        q = self.model.encode([f"query: {query}"], normalize_embeddings=True)[0]
        best = {}
        for i, s in enumerate(self.emb @ q):
            d = self.chunks[i][0]
            if d not in best or s > best[d][0]:
                best[d] = (float(s), i)
        return sorted(((d, s, i) for d, (s, i) in best.items()), key=lambda x: -x[1])


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: RRF(d) = jumlah 1 / (k + peringkat d di tiap metode)."""
    fused = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, 1):
            fused[d] = fused.get(d, 0.0) + 1 / (k + r)
    return sorted(fused.items(), key=lambda x: (-x[1], int(x[0][1:])))
