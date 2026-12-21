"""Offline sentence embeddings with the original MiniLM pooling recipe."""
from functools import lru_cache

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from .extraction import ROOT

MODEL_DIR = ROOT / "models/minilm"


@lru_cache(maxsize=1)
def encoder():
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=256)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(MODEL_DIR / "model.onnx"), options,
                                           providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(texts):
    """Return unit vectors. Batch padding is masked out of the mean."""
    if not texts:
        return np.empty((0, 384), dtype=np.float32)
    tokenizer, session = encoder()
    arrays = []
    for index in range(0, len(texts), 24):
        encoded = tokenizer.encode_batch(texts[index:index + 24])
        inputs = {"input_ids": np.asarray([sample.ids for sample in encoded], dtype=np.int64),
                  "attention_mask": np.asarray([sample.attention_mask for sample in encoded], dtype=np.int64),
                  "token_type_ids": np.asarray([sample.type_ids for sample in encoded], dtype=np.int64)}
        state = session.run(None, {item.name: inputs[item.name] for item in session.get_inputs()})[0]
        mask = inputs["attention_mask"][..., None]
        pooled = np.sum(state * mask, axis=1) / np.maximum(np.sum(mask, axis=1), 1)
        norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
        arrays.append((pooled / norms).astype(np.float32))
    return np.concatenate(arrays)


@lru_cache(maxsize=4096)
def address_vector(address):
    return embed([address])[0]

