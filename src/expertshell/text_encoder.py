"""CPU-scale, length-invariant text quality encoder for `neuro-keepdrop`.

Combines:
  1. Length-normalized structural linguistic ratios & entropy (18 dims, zero raw length).
  2. Char_wb n-gram TF-IDF -> TruncatedSVD (L2-normalized).
  3. Optional Word n-gram TF-IDF -> TruncatedSVD (L2-normalized).

All stateful transforms (TF-IDF vocabulary/IDF, SVD components, StandardScaler
for structural features) are fit strictly on training data and serialized to
JSON + NPZ so inference needs no PyTorch and reproduces training features.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

VOWELS = set("aeiouAEIOU")
CONSONANTS_LOW = set("bcdfghjklmnpqrstvwxyz")
CODE_SYMBOLS = set("{}[]()=<>:;/\\_|`~^")
SENT_PUNCT = set(".,!?")


def struct_features(texts: list[str]) -> np.ndarray:
    """Compute 18 length-normalized structural & repetition features per text."""
    feats = np.zeros((len(texts), 18), dtype=np.float32)
    for i, raw in enumerate(texts):
        t = raw or ""
        n_ch = max(1, len(t))
        n_non_sp = max(1, sum(1 for c in t if not c.isspace()))

        n_alpha = sum(1 for c in t if c.isalpha())
        n_ascii_alpha = sum(1 for c in t if ("a" <= c <= "z") or ("A" <= c <= "Z"))
        n_digit = sum(1 for c in t if c.isdigit())
        n_space = sum(1 for c in t if c.isspace())
        n_non_ascii = sum(1 for c in t if ord(c) > 127)
        n_upper = sum(1 for c in t if "A" <= c <= "Z")
        n_vowel = sum(1 for c in t if c in VOWELS)
        t_no_danmaku_sep = t.replace(" / ", " ")
        n_code_sym = sum(1 for c in t_no_danmaku_sep if c in CODE_SYMBOLS)
        n_sent_punc = sum(1 for c in t if c in SENT_PUNCT)
        has_repl = 1.0 if "\ufffd" in t else 0.0

        # Max consonant run & max consecutive identical char run
        max_cons = 0
        cur_cons = 0
        max_crep = 0
        cur_crep = 0
        prev_c = ""
        for ch in t.lower():
            if ch in CONSONANTS_LOW:
                cur_cons += 1
                if cur_cons > max_cons:
                    max_cons = cur_cons
            else:
                cur_cons = 0
            if not ch.isspace() and ch == prev_c:
                cur_crep += 1
            else:
                cur_crep = 1 if not ch.isspace() else 0
            if cur_crep > max_crep:
                max_crep = cur_crep
            prev_c = ch

        # Normalized character Shannon entropy
        cc = Counter(t)
        ent = 0.0
        for cnt in cc.values():
            p = cnt / n_ch
            ent -= p * math.log2(p)

        # Word-level repetition ratios (strictly normalized)
        words = [w.strip(".,!?\"'").lower() for w in t.split() if w.strip(".,!?\"'")]
        n_w = len(words)
        if n_w > 0:
            wc = Counter(words)
            ttr = len(wc) / n_w
            top_word_ratio = wc.most_common(1)[0][1] / n_w
            consec_rep = sum(1 for a, b in zip(words, words[1:]) if a == b) / max(1, n_w - 1)
            avg_wlen = min(1.0, sum(len(w) for w in words) / (n_w * 15.0))
        else:
            ttr, top_word_ratio, consec_rep, avg_wlen = 0.0, 1.0, 0.0, 0.0

        # Bigram repetition ratio
        if n_w >= 4:
            bg = Counter(zip(words, words[1:]))
            bigram_rep = bg.most_common(1)[0][1] / (n_w - 1)
        else:
            bigram_rep = 0.0

        slash_sep = t.count(" / ") / max(1, n_w)

        feats[i] = [
            n_alpha / n_ch,
            n_ascii_alpha / n_ch,
            n_digit / n_ch,
            n_space / n_ch,
            n_non_ascii / n_ch,
            has_repl,
            n_upper / max(1, n_ascii_alpha),
            n_vowel / max(1, n_ascii_alpha),
            min(1.0, max_cons / 10.0),
            min(1.0, max_crep / 10.0),
            min(1.0, ent / 5.0),
            ttr,
            top_word_ratio,
            consec_rep,
            bigram_rep,
            avg_wlen,
            n_code_sym / n_non_sp,
            min(1.0, n_sent_punc / max(1, n_w)),
        ]
    return feats


class TextQualityEncoder:
    """Fit-transform & pure-numpy serializable text quality feature extractor."""

    def __init__(self, char_dim: int = 96, word_dim: int = 64, use_word: bool = True, seed: int = 0) -> None:
        self.char_dim = char_dim
        self.word_dim = word_dim
        self.use_word = use_word
        self.seed = seed
        self.scaler = StandardScaler()
        self.char_vec: TfidfVectorizer | None = None
        self.char_svd: TruncatedSVD | None = None
        self.word_vec: TfidfVectorizer | None = None
        self.word_svd: TruncatedSVD | None = None
        self._loaded_state: dict | None = None

    @property
    def dim(self) -> int:
        return 18 + self.char_dim + (self.word_dim if self.use_word else 0)

    def fit(self, texts: list[str]) -> "TextQualityEncoder":
        sf = struct_features(texts)
        self.scaler.fit(sf)

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=12000
        )
        xc = self.char_vec.fit_transform(texts)
        self.char_svd = TruncatedSVD(n_components=self.char_dim, random_state=self.seed)
        self.char_svd.fit(xc)

        if self.use_word:
            self.word_vec = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                token_pattern=r"(?u)\b\w+\b",
                sublinear_tf=True,
                min_df=3,
                max_features=8000,
            )
            xw = self.word_vec.fit_transform(texts)
            self.word_svd = TruncatedSVD(n_components=self.word_dim, random_state=self.seed)
            self.word_svd.fit(xw)
        return self

    @staticmethod
    def _l2(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return (x / np.clip(norms, 1e-12, None)).astype(np.float32)

    def transform(self, texts: list[str]) -> np.ndarray:
        sf = struct_features(texts)
        parts = [self.scaler.transform(sf).astype(np.float32)]
        assert self.char_vec is not None and self.char_svd is not None
        xc = self.char_vec.transform(texts)
        zc = self._l2(self.char_svd.transform(xc))
        parts.append(zc)
        if self.use_word:
            assert self.word_vec is not None and self.word_svd is not None
            xw = self.word_vec.transform(texts)
            zw = self._l2(self.word_svd.transform(xw))
            parts.append(zw)
        return np.hstack(parts).astype(np.float32)

    def save(self, out_dir: str | Path) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        assert self.char_vec is not None and self.char_svd is not None
        arrays = {
            "scaler_mean": self.scaler.mean_.astype(np.float32),
            "scaler_scale": self.scaler.scale_.astype(np.float32),
            "char_idf": self.char_vec.idf_.astype(np.float32),
            "char_svd": self.char_svd.components_.astype(np.float32),
        }
        meta = {
            "char_dim": self.char_dim,
            "word_dim": self.word_dim,
            "use_word": self.use_word,
            "seed": self.seed,
            "dim": self.dim,
            "char_vocab": {k: int(v) for k, v in self.char_vec.vocabulary_.items()},
        }
        if self.use_word:
            assert self.word_vec is not None and self.word_svd is not None
            arrays["word_idf"] = self.word_vec.idf_.astype(np.float32)
            arrays["word_svd"] = self.word_svd.components_.astype(np.float32)
            meta["word_vocab"] = {k: int(v) for k, v in self.word_vec.vocabulary_.items()}
        np.savez_compressed(d / "encoder_arrays.npz", **arrays)
        (d / "encoder.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, out_dir: str | Path) -> "TextQualityEncoder":
        d = Path(out_dir)
        meta = json.loads((d / "encoder.json").read_text(encoding="utf-8"))
        arr = np.load(d / "encoder_arrays.npz", allow_pickle=False)
        enc = cls(
            char_dim=meta["char_dim"],
            word_dim=meta["word_dim"],
            use_word=meta["use_word"],
            seed=meta["seed"],
        )
        enc.scaler.mean_ = arr["scaler_mean"].astype(np.float64)
        enc.scaler.scale_ = arr["scaler_scale"].astype(np.float64)
        enc.scaler.var_ = (enc.scaler.scale_ ** 2)
        enc.scaler.n_features_in_ = len(enc.scaler.mean_)

        # Reconstruct sklearn vectorizers cleanly from saved vocabulary + idf
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        cv.vocabulary_ = {k: int(v) for k, v in meta["char_vocab"].items()}
        cv.idf_ = arr["char_idf"].astype(np.float64)
        cv._tfidf._idf_diag = None
        from scipy.sparse import diags
        cv._tfidf.idf_ = cv.idf_
        cv._tfidf._idf_diag = diags(cv.idf_, offsets=0, shape=(len(cv.idf_), len(cv.idf_)), format="csr")
        enc.char_vec = cv

        cs = TruncatedSVD(n_components=meta["char_dim"], random_state=meta["seed"])
        cs.components_ = arr["char_svd"].astype(np.float64)
        enc.char_svd = cs

        if meta["use_word"]:
            wv = TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", sublinear_tf=True
            )
            wv.vocabulary_ = {k: int(v) for k, v in meta["word_vocab"].items()}
            wv.idf_ = arr["word_idf"].astype(np.float64)
            wv._tfidf.idf_ = wv.idf_
            wv._tfidf._idf_diag = diags(wv.idf_, offsets=0, shape=(len(wv.idf_), len(wv.idf_)), format="csr")
            enc.word_vec = wv

            ws = TruncatedSVD(n_components=meta["word_dim"], random_state=meta["seed"])
            ws.components_ = arr["word_svd"].astype(np.float64)
            enc.word_svd = ws
        return enc
