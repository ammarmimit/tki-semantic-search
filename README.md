# Pencarian Semantik Kesehatan: Tugas 3 Temu Kembali Informasi

Kelompok 21, Kelas B: Zaky Naufal Attaqi (202310370311455), Fadgham Ammar Hibatullah (202310370311467).

Pencarian pada 305 artikel kesehatan Wikipedia bahasa Indonesia dengan empat metode: Semantic Search
(`intfloat/multilingual-e5-small`), Hybrid Search (BM25 + Semantic dengan RRF), BM25, dan TF-IDF + cosine.

## Isi

```
Tugas3_Semantic_Search.ipynb   embedding, pencarian, perbandingan, dan evaluasi
app.py                         prototipe Streamlit
src/                           kode pencarian (metode klasik dari Tugas 2, semantic, hybrid)
data/                          dataset Tugas 1 yang sudah dibersihkan
evaluation/                    query, ground truth, dan hasil evaluasi
index/                         inverted index dan embedding dokumen
```

## Menjalankan prototipe

```
pip install -r requirements.txt
streamlit run app.py
```

Model (sekitar 470 MB) diunduh dari Hugging Face saat pertama kali dijalankan.

## Menjalankan notebook

Buka di Google Colab, lalu pilih **Runtime → Run all**.

## Sumber dan lisensi

Teks artikel: Wikipedia bahasa Indonesia, CC BY-SA 4.0. URL tiap artikel ada di kolom `url` dataset.
Model: https://huggingface.co/intfloat/multilingual-e5-small (lisensi MIT).
