"""Frozen text encoders for ScholarStream VIGIL (SPECTER2, HuggingFace mean-pool, and deterministic mock)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D array and return float32."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, np.float32(1e-12))
    normalized = arr / norms
    return normalized.astype(np.float32, copy=False)


@runtime_checkable
class TextEncoderProtocol(Protocol):
    """Interface for frozen text encoders producing L2-normalized embeddings."""

    encoder_version: str
    dim: int
    sep_token: str

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]: ...


class DeterministicMockEncoder:
    """Fast, deterministic hash-based encoder for unit tests and CI without model weights."""

    def __init__(
        self,
        dim: int = 768,
        encoder_version: str = "mock+hash@v1",
        sep_token: str = " [SEP] ",
        l2_normalize: bool = True,
    ) -> None:
        self.dim = dim
        self.encoder_version = encoder_version
        self.sep_token = sep_token
        self.l2_normalize = l2_normalize

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Generate deterministic float32 vectors from BLAKE2b digests of each text."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        rows = np.empty((len(texts), self.dim), dtype=np.float32)
        for idx, text in enumerate(texts):
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            seed = int.from_bytes(digest, "big")
            rng = np.random.default_rng(seed)
            rows[idx] = rng.standard_normal(self.dim, dtype=np.float32)

        return l2_normalize_rows(rows) if self.l2_normalize else rows

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Approximate token count via whitespace splitting."""
        return [len(t.split()) for t in texts]


class _BaseHuggingFaceEncoder:
    """Shared frozen HuggingFace transformer encoder with strict requires_grad=False."""

    def __init__(
        self,
        model_id: str,
        encoder_version: str,
        max_length: int = 512,
        l2_normalize: bool = True,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.encoder_version = encoder_version
        self.max_length = max_length
        self.l2_normalize = l2_normalize
        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.sep_token: str = f" {self.tokenizer.sep_token} " if self.tokenizer.sep_token else " [SEP] "
        self.model = self._load_model(model_id)
        self._freeze_model()
        self.dim: int = int(self.model.config.hidden_size)

    def _load_model(self, model_id: str) -> Any:
        from transformers import AutoModel

        return AutoModel.from_pretrained(model_id)

    def _freeze_model(self) -> None:
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.to(self.device)

    def _pool(self, outputs: Any, attention_mask: Any) -> Any:
        raise NotImplementedError

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts in batches with frozen weights and optional L2 normalization."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        n = len(texts)
        order = sorted(range(n), key=lambda i: len(texts[i]))
        ordered_texts = [texts[i] for i in order]

        chunks: list[np.ndarray] = []
        with self._torch.inference_mode():
            for start in range(0, n, batch_size):
                batch = ordered_texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self.model(**encoded)
                pooled = self._pool(outputs, encoded["attention_mask"])
                chunks.append(pooled.detach().cpu().numpy().astype(np.float32, copy=False))

        sorted_matrix = np.vstack(chunks)
        matrix = np.empty_like(sorted_matrix)
        matrix[order] = sorted_matrix
        return l2_normalize_rows(matrix) if self.l2_normalize else matrix

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Count actual token lengths prior to max_length truncation."""
        if not texts:
            return []
        encoded = self.tokenizer(list(texts), truncation=False, padding=False)
        return [len(ids) for ids in encoded["input_ids"]]


class Specter2Encoder(_BaseHuggingFaceEncoder):
    """Frozen SPECTER2 encoder with optional classification adapter and CLS pooling."""

    def __init__(
        self,
        model_id: str = "allenai/specter2_base",
        adapter_name: str | None = "allenai/specter2",
        adapter_task: str = "classification",
        encoder_version: str = "specter2_base+cls@v1",
        max_length: int = 512,
        l2_normalize: bool = True,
        device: str | None = None,
    ) -> None:
        self.adapter_name = adapter_name
        self.adapter_task = adapter_task
        super().__init__(
            model_id=model_id,
            encoder_version=encoder_version,
            max_length=max_length,
            l2_normalize=l2_normalize,
            device=device,
        )

    def _load_model(self, model_id: str) -> Any:
        if self.adapter_name is None:
            return super()._load_model(model_id)
        from adapters import AutoAdapterModel

        model = AutoAdapterModel.from_pretrained(model_id)
        loaded_name = model.load_adapter(self.adapter_name, source="hf", set_active=True)
        model.set_active_adapters(loaded_name)
        return model

    def _pool(self, outputs: Any, attention_mask: Any) -> Any:
        return outputs.last_hidden_state[:, 0]


class HuggingFaceMeanPoolEncoder(_BaseHuggingFaceEncoder):
    """Frozen HuggingFace encoder using attention-masked mean pooling (e.g. BGE, SciBERT)."""

    def _pool(self, outputs: Any, attention_mask: Any) -> Any:
        mask = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        summed = (outputs.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts
