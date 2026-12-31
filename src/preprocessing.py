"""Tahap 1 - Prapemrosesan.

Urutan: normalisasi -> case folding -> tokenisasi -> stopword removal -> stemming.
Fungsi preprocess() dipakai untuk dokumen DAN query supaya term keduanya cocok.
"""
import csv
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "dataset_crawling_ir.csv"
CLEAN_CSV = ROOT / "data" / "dataset_preprocessed.csv"
STEM_CACHE = ROOT / "index" / "stem_cache.json"

STOPWORDS = set(StopWordRemoverFactory().get_stop_words())
_stemmer = StemmerFactory().create_stemmer()
# kamus Sastrawi berupa list (pencarian lambat); set memberi hasil sama tetapi jauh lebih cepat
_kamus = _stemmer.delegatedStemmer.dictionary
_kamus.words = set(_kamus.words)
_cache = json.loads(STEM_CACHE.read_text(encoding="utf-8")) if STEM_CACHE.exists() else {}


# ---------- fungsi teks ----------
def normalize(text):
    """Hapus sisa markup wiki, samakan bentuk Unicode, buang diakritik (Dubé -> Dube)."""
    text = re.sub(r"\[\[|\]\]|\{\{|\}\}", " ", text)
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text):
    """Ambil deretan huruf/angka. Tanda hubung memisah: covid-19 -> covid, 19."""
    return re.findall(r"[a-z0-9]+", text)


def stem(word):
    """Stemming Sastrawi; hasil per kata disimpan di cache karena Sastrawi lambat."""
    if word not in _cache:
        _cache[word] = _stemmer.stem(word)
    return _cache[word]


def preprocess(text):
    """Teks -> daftar term. Huruf tunggal dipertahankan karena bermakna (vitamin D)."""
    tokens = tokenize(normalize(text).lower())
    tokens = [t for t in tokens if t not in STOPWORDS]
    return [s for s in (stem(t) for t in tokens) if s]


def preprocess_steps(text):
    """Seperti preprocess(), tetapi mengembalikan hasil tiap langkah untuk ditampilkan."""
    folded = normalize(text).lower()
    tokens = tokenize(folded)
    kept = [t for t in tokens if t not in STOPWORDS]
    return {"case folding + normalisasi": folded, "tokenisasi": tokens,
            "stopword removal": kept, "stemming": [stem(t) for t in kept]}


# ---------- dataset ----------
def load_raw(path=RAW_CSV):
    """Baca dataset Tugas 1 dan sambung kembali artikel yang terpotong.

    File ini pernah disimpan ulang lewat Excel. Excel membatasi satu sel 32.767
    karakter, sehingga sisa artikel panjang berpindah ke baris berikutnya
    (baris tanpa doc_id). Sisa itu disambungkan ke dokumen sebelumnya.
    """
    csv.field_size_limit(10 ** 9)
    docs, repaired = [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            while row and row[-1] == "":        # kolom kosong tambahan dari Excel
                row.pop()
            if not row:
                continue
            if re.fullmatch(r"D\d+", row[0]):
                docs.append(row)
            else:                                # sambungan: [potongan..., crawl_date]
                docs[-1][3] += ",".join(row[:-1])
                docs[-1].append(row[-1])
                repaired.append(docs[-1][0])
    df = pd.DataFrame(docs, columns=["doc_id", "title", "url", "content", "crawl_date"])
    return df, repaired


def build_dataset():
    """Bersihkan dataset, tangani nilai kosong/duplikat, simpan dataset_preprocessed.csv."""
    df, repaired = load_raw()
    report = {"baris_awal": len(df), "disambung": repaired}
    empty = df[["doc_id", "title", "url", "content"]].fillna("").apply(
        lambda c: c.str.strip().eq("")).any(axis=1)
    report["kosong"] = int(empty.sum())
    df = df[~empty]
    dup = df.duplicated("url") | df.duplicated("content")
    report["duplikat"] = int(dup.sum())
    df = df[~dup].copy()
    report["markup"] = df.loc[df["content"].str.contains(r"\[\[|\]\]|\{\{|\}\}"), "doc_id"].tolist()
    df["content"] = (df["content"].str.replace(r"\[\[|\]\]|\{\{|\}\}", " ", regex=True)
                     .str.replace('"{2,}', '"', regex=True)
                     .str.replace(r"\s+", " ", regex=True).str.strip())
    # judul ikut diindeks karena paling ringkas menyatakan topik dokumen
    df["tokens"] = [" ".join(preprocess(t + " " + c)) for t, c in zip(df["title"], df["content"])]
    df["n_tokens"] = df["tokens"].str.split().str.len()
    report["dokumen_akhir"] = len(df)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8")
    STEM_CACHE.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")
    return df, report
