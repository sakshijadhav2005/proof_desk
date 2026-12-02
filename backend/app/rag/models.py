"""Embedding and reranking models. Torch is imported only when a real model is created, so
tests and CI run without it."""

import os
from pathlib import Path
from typing import Protocol

# Keep the 4.5 GB of weights next to the project, not on the system drive.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[3] / ".cache/huggingface"))
# Must be set before torch starts CUDA. With driver 529 and torch cu126, the default fails
# with "CUDA-capable device(s) is/are busy or unavailable".
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")

EMBED_MODEL = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")
RERANK_MODEL = ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance from 0 to 1 for each text."""


class _Bge:
    def __init__(self, auto_class: str, model: tuple[str, str]):
        import torch
        import transformers

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        name, revision = model
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=revision)
        self._model = getattr(transformers, auto_class).from_pretrained(
            name, revision=revision, dtype=dtype, low_cpu_mem_usage=True,
        ).to(self._device).eval()

    def _batches(self, items: list, size: int = 16):
        for i in range(0, len(items), size):
            yield items[i:i + size]

    def _forward(self, *texts: list[str]):
        inputs = self._tokenizer(*texts, padding=True, truncation=True, max_length=512,
                                 return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            return self._model(**inputs)

    def _checked(self, tensor):
        # Some GTX 16-series cards return NaN at half precision. Fail loudly.
        if not bool(self._torch.isfinite(tensor).all()):
            raise RuntimeError("model produced non-finite values")
        return tensor.float().cpu().tolist()


class BgeEmbedder(_Bge):
    def __init__(self):
        super().__init__("AutoModel", EMBED_MODEL)

    def embed(self, texts):
        out = []
        for batch in self._batches(texts):
            cls = self._forward(batch).last_hidden_state[:, 0]
            out += self._checked(self._torch.nn.functional.normalize(cls.float(), dim=-1))
        return out


class BgeReranker(_Bge):
    def __init__(self):
        super().__init__("AutoModelForSequenceClassification", RERANK_MODEL)

    def score(self, query, texts):
        out = []
        for batch in self._batches(texts):
            logits = self._forward([query] * len(batch), batch).logits.view(-1)
            out += self._checked(self._torch.sigmoid(logits.float()))
        return out


def load_for(mode: str) -> tuple[BgeEmbedder | None, BgeReranker | None]:
    """Only what a search mode needs. Dense leaves the reranker, 2.3 GB, unloaded."""
    if mode == "rerank":
        return load_models()
    return (BgeEmbedder(), None) if mode == "dense" else (None, None)


def load_models() -> tuple[BgeEmbedder, BgeReranker]:
    """Reranker first: on an 8 GB Windows machine, mapping its weights after the embedder is
    loaded can run out of memory (os error 1455)."""
    reranker = BgeReranker()
    return BgeEmbedder(), reranker
