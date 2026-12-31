"""Encoder E5 versi ONNX untuk aplikasi web.

Bobot modelnya sama dengan yang dipakai SentenceTransformer di notebook, tetapi
dijalankan dengan onnxruntime tanpa PyTorch supaya ringan di Streamlit Cloud.
"""
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .semantic import MODEL_NAME


class OnnxE5:
    def __init__(self, repo=MODEL_NAME):
        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "onnx/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.session = ort.InferenceSession(hf_hub_download(repo, "onnx/model.onnx"),
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts, normalize_embeddings=True):
        out = []
        for text in texts:
            ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
            hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            v = hidden[0].mean(axis=0)                       # mean pooling seluruh token
            out.append(v / np.linalg.norm(v) if normalize_embeddings else v)
        return np.array(out, dtype=np.float32)
