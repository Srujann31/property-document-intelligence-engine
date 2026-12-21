# Bundled embedding model

The ONNX graph and tokenizer are from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) at the revision recorded in `REVISION.txt`. The checkpoint is licensed under Apache 2.0. The ONNX asset upstream is `onnx/model_quint8_avx2.onnx`. This project uses it for local CPU feature extraction, with attention-mask mean pooling and unit normalization. Model assets are unchanged apart from the local filename of the ONNX graph. See [LICENSE](LICENSE) and the upstream model card.

