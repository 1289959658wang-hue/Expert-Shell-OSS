"""CPU ONNX multilingual-e5-small-int8 text encoder utility.

Enforces a deterministic ONNX embedding runtime contract:
- Artifact dir: configured via `model_dir` argument or `EXPERTSHELL_E5_MODEL_DIR` env var
- SHA-256 verification against `manifest.json`
- `dim = 384`, `pooling = "mean"`, `normalize = "l2"`, `max_tokens = 128`
- `apply_prefix = True` prepends `"query: "` (for user chat turns)
- `apply_prefix = False` omits prefix (for screen OCR text)
- Blank/whitespace-only text returns 384 zeros
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DEFAULT_E5_DIR = Path(os.environ.get("EXPERTSHELL_E5_MODEL_DIR", "models/multilingual-e5-small-int8"))
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "e5_embeddings"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


@dataclass(frozen=True)
class E5Manifest:
    name: str
    dim: int
    pooling: str
    normalize: str
    query_prefix: str
    max_tokens: int
    model_sha256: str
    tokenizer_sha256: str

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "E5Manifest":
        root = Path(model_dir)
        raw = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
        return cls(
            name=str(raw["name"]),
            dim=int(raw["dim"]),
            pooling=str(raw.get("pooling", "mean")).lower(),
            normalize=str(raw.get("normalize", "l2")).lower(),
            query_prefix=str(raw.get("query_prefix", "query: ")),
            max_tokens=int(raw.get("max_tokens", 128)),
            model_sha256=str(raw["model_sha256"]).lower(),
            tokenizer_sha256=str(raw["tokenizer_sha256"]).lower(),
        )


class E5OnnxEncoder:
    """Deterministic CPU INT8 E5-small encoder with on-disk SHA-256 keyed cache."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_E5_DIR,
        *,
        cpu_threads: int = 4,
        verify_checksums: bool = True,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.manifest = E5Manifest.from_dir(self.model_dir)
        onnx_path = self.model_dir / "model.onnx"
        tok_path = self.model_dir / "tokenizer.json"

        if verify_checksums:
            actual_model = _sha256_file(onnx_path)
            if actual_model != self.manifest.model_sha256:
                raise ValueError(
                    f"model.onnx sha256 mismatch: {actual_model} != {self.manifest.model_sha256}"
                )
            actual_tok = _sha256_file(tok_path)
            if actual_tok != self.manifest.tokenizer_sha256:
                raise ValueError(
                    f"tokenizer.json sha256 mismatch: {actual_tok} != {self.manifest.tokenizer_sha256}"
                )

        self._tokenizer = Tokenizer.from_file(str(tok_path))
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(cpu_threads)
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: dict[tuple[str, bool], np.ndarray] = {}

    @property
    def dim(self) -> int:
        return self.manifest.dim

    def _cache_file(self, cleaned: str, apply_prefix: bool) -> Path | None:
        if self._cache_dir is None:
            return None
        tag = f"{self.manifest.model_sha256[:12]}|{'q' if apply_prefix else 'raw'}|{cleaned}"
        key = hashlib.sha256(tag.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{key}.npy"

    def encode_one(self, text: str, *, apply_prefix: bool = True) -> np.ndarray:
        cleaned = (text or "").strip()
        if not cleaned:
            return np.zeros(self.manifest.dim, dtype=np.float32)

        mem_key = (cleaned, bool(apply_prefix))
        if mem_key in self._mem_cache:
            return self._mem_cache[mem_key]

        cpath = self._cache_file(cleaned, bool(apply_prefix))
        if cpath is not None and cpath.exists():
            vec = np.load(cpath, allow_pickle=False).astype(np.float32)
            self._mem_cache[mem_key] = vec
            return vec

        prompt = f"{self.manifest.query_prefix}{cleaned}" if apply_prefix else cleaned
        enc = self._tokenizer.encode(prompt)
        max_len = self.manifest.max_tokens
        ids = enc.ids[:max_len]
        mask = enc.attention_mask[:max_len]
        if not ids:
            return np.zeros(self.manifest.dim, dtype=np.float32)

        input_ids = np.asarray([ids], dtype=np.int64)
        attn_mask = np.asarray([mask], dtype=np.int64)
        feed = {}
        for name in self._input_names:
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = attn_mask
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(input_ids)

        out = self._session.run(None, feed)[0]
        if out.ndim == 3:
            if self.manifest.pooling == "cls":
                vec = out[0, 0]
            else:
                weights = attn_mask[0].astype(np.float32)[:, None]
                denom = max(float(weights.sum()), 1e-9)
                vec = (out[0] * weights).sum(axis=0) / denom
        else:
            vec = out[0]

        vec = vec.astype(np.float32)
        if self.manifest.normalize == "l2":
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec = vec / norm

        if cpath is not None:
            np.save(cpath, vec)
        self._mem_cache[mem_key] = vec
        return vec

    def encode_batch(
        self, texts: Sequence[str], *, apply_prefix: bool = True
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.manifest.dim), dtype=np.float32)
        rows = [self.encode_one(t, apply_prefix=apply_prefix) for t in texts]
        return np.vstack(rows).astype(np.float32)
