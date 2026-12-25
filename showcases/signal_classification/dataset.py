"""Cross-Modal 1D Waveform + 2D Spectrogram Signal Dataset Pipeline (Zero Leakage).

Primary dataset:
  - Open-source Free Spoken Digit Dataset (FSDD): 3,000 real human spoken digit
    recordings (digits 0-9 across 6 real speakers at 8 kHz, 16-bit mono WAV),
    parsed purely with Python stdlib ``wave``/``zipfile`` + ``numpy`` + ``scipy.signal``.
  - Split hygiene (100% leak-free):
      * ``test_unseen_speaker``: all 500 recordings from held-out speaker ``yweweler``
        (zero recordings from this speaker ever appear in train or val).
      * Remaining 5 speakers (2,500 recordings): deterministic stratified split per
        (speaker, digit) cell -> 1,750 train (70%) / 350 val (14%) / 400 test_in_dist (16%).
      * ``test_ood``: 400 realistic unknown-sound OOD audio clips (environmental
        broadband/pink/brown noise, linear/log chirp sweeps, dual-tone/FM sirens,
        clipped static/impulse bursts) at identical 8 kHz sample rate and durations,
        NEVER present in training, to benchmark OOD unknown-sound abstention.

Deterministic offline fallback:
  - If FSDD cache is absent and GitHub is unreachable within 20s, automatically falls
    back to a challenging deterministic 8-class Bio-Acoustic & Cardiac Waveform
    Benchmark synthesized with ``scipy.signal`` (with heavy SNR noise, frequency
    drift, phase jitter, baseline wander, and unseen OOD artifact classes).

Feature blocks (3 orthogonal representations per clip):
  1. ``spec_2d`` (512D = 2 x 16 x 16): 16-band log-Mel STFT spectrogram + delta-time
     derivative, standardized strictly with train-split mean/std -> feeds ``bidir_cnn``.
  2. ``seq_1d`` (160D = 16 x 10): 16-step temporal sequence of per-frame log-energy,
     delta log-energy, 6 coarse sub-band log-energies, zero-crossing rate, and
     spectral centroid -> feeds ``causal_tcn`` as [N, 16, 10] and numerical leaves.
  3. ``acoustic_stats`` (24D): global waveform & spectral statistics (duration,
     active ratio, RMS, crest factor, clipping fraction, ZCR, centroid, bandwidth,
     rolloff, spectral flatness, flux, autocorrelation F0 pitch/periodicity,
     skewness, log-kurtosis, low/high band ratio) -> feeds numerical leaves.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import time
import urllib.request
import wave
import zipfile
from typing import Any

import numpy as np
from scipy import signal as sp_signal

FSDD_URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
TARGET_SR = 8000
SPEC_CH = 2
SPEC_H = 16
SPEC_W = 16
SPEC_DIM = SPEC_CH * SPEC_H * SPEC_W  # 512
SEQ_STEPS = 16
SEQ_FRAME_DIM = 10
SEQ_DIM = SEQ_STEPS * SEQ_FRAME_DIM  # 160
STATS_DIM = 24
TOTAL_FLAT_DIM = SPEC_DIM + SEQ_DIM + STATS_DIM  # 696
HELD_OUT_SPEAKER = "yweweler"


@dataclass
class SignalBundle:
    """Complete multi-view signal dataset bundle with strict split isolation."""

    dataset_name: str
    dataset_source: str
    class_names: list[str]
    num_classes: int
    sample_rate: int
    # Core train / val / test_in_dist / test_unseen_speaker / test_ood arrays
    # Flat features: [spec_2d (512), seq_1d (160), acoustic_stats (24)] = 696D
    # Note: spec_2d is strictly train-only standardized; seq_1d & acoustic_stats are raw
    # so expert-shell's baked zscore layer fits strictly on train inside ONNX!
    X_flat: np.ndarray
    X_spec: np.ndarray  # [N, 512] strictly train-only standardized
    X_seq: np.ndarray   # [N, 16, 10] raw temporal sequence (expert-shell bakes zscore)
    X_stats: np.ndarray  # [N, 24] raw global acoustic statistics
    y: np.ndarray       # [N] int64 class index
    split: np.ndarray   # [N] str: 'train' | 'val' | 'test_in_dist' | 'test_unseen_speaker'
    speaker: np.ndarray  # [N] str speaker/subject ID
    recording_id: np.ndarray  # [N] str unique clip ID
    # Out-of-distribution unknown-sound evaluation set
    X_ood_flat: np.ndarray
    X_ood_spec: np.ndarray
    X_ood_seq: np.ndarray
    X_ood_stats: np.ndarray
    ood_category: np.ndarray  # [N_ood] str OOD noise family
    # Train-only normalization statistics for spec_2d (for reproducibility/auditing)
    spec_mean: np.ndarray
    spec_std: np.ndarray
    meta: dict[str, Any]


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int = TARGET_SR,
    n_fft: int = 256,
    n_mels: int = SPEC_H,
    fmin: float = 60.0,
    fmax: float = 3800.0,
) -> np.ndarray:
    """Triangular Mel filterbank matrix of shape ``[n_mels, n_fft // 2 + 1]``."""
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float64)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(1e-9, f_c - f_l)
        dn = (f_r - freqs) / max(1e-9, f_r - f_c)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
        s = fb[m].sum()
        if s > 1e-12:
            fb[m] /= s
    return fb


_MEL_FB_16 = _build_mel_filterbank(TARGET_SR, n_fft=256, n_mels=SPEC_H, fmin=60.0, fmax=3800.0)
_SUBBAND_EDGES_HZ = [60.0, 250.0, 550.0, 1000.0, 1700.0, 2600.0, 3800.0]


def _resample_time_2d(mat: np.ndarray, target_w: int) -> np.ndarray:
    """Linearly interpolate a ``[H, T]`` time-frequency matrix to ``[H, target_w]``."""
    h, t = mat.shape
    if t == target_w:
        return mat.copy()
    if t <= 1:
        return np.repeat(mat[:, :1], target_w, axis=1)
    src_x = np.linspace(0.0, 1.0, t, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, target_w, dtype=np.float64)
    out = np.empty((h, target_w), dtype=np.float64)
    for r in range(h):
        out[r] = np.interp(dst_x, src_x, mat[r])
    return out


def _trim_silence(x: np.ndarray, sr: int) -> np.ndarray:
    """Gentle energy-based silence trimming preserving active signal core."""
    n = len(x)
    min_len = int(0.12 * sr)
    if n <= min_len:
        return x
    win = max(32, int(0.020 * sr))
    hop = max(16, int(0.005 * sr))
    n_frames = max(1, (n - win) // hop + 1)
    env = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win]
        env[i] = np.sqrt(np.mean(seg * seg) + 1e-12)
    peak_env = float(np.max(env))
    if peak_env < 1e-6:
        return x
    active = np.flatnonzero(env > 0.04 * peak_env)
    if len(active) == 0:
        return x
    pad = int(0.025 * sr)
    i0 = max(0, int(active[0]) * hop - pad)
    i1 = min(n, int(active[-1]) * hop + win + pad)
    if (i1 - i0) < min_len:
        return x
    return x[i0:i1]


def extract_signal_features(wav_f32: np.ndarray, sr: int = TARGET_SR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract orthogonal ``(spec_2d_raw [512], seq_1d [16, 10], acoustic_stats [24])`` from mono audio.

    Pure ``numpy`` + ``scipy.signal``; strictly per-clip (zero cross-sample leakage).
    """
    x = np.asarray(wav_f32, dtype=np.float64).reshape(-1)
    if len(x) < 256:
        x = np.pad(x, (0, 256 - len(x)))
    x = x - float(np.mean(x))

    # --- Global raw physical properties (before amplitude normalization) ---
    raw_dur = float(len(x)) / float(sr)
    raw_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    raw_peak = float(np.max(np.abs(x)) + 1e-12)
    crest_factor = raw_peak / max(raw_rms, 1e-8)
    clip_frac = float(np.mean(np.abs(x) >= 0.92 * raw_peak))

    # Active region cropping + unit-RMS normalization for speaker-gain invariance
    x_act = _trim_silence(x, sr)
    active_ratio = float(len(x_act)) / float(max(1, len(x)))
    act_rms = float(np.sqrt(np.mean(x_act * x_act) + 1e-12))
    x_u = x_act / max(act_rms, 1e-4)

    # Mild pre-emphasis for formant & fricative clarity in spectrogram
    x_pe = np.empty_like(x_u)
    x_pe[0] = x_u[0]
    x_pe[1:] = x_u[1:] - 0.95 * x_u[:-1]

    # --- Block 1: 2D Mel Spectrogram + Delta-Time Derivative (2 x 16 x 16 = 512) ---
    nperseg = min(256, len(x_pe))
    noverlap = int(0.75 * nperseg)
    freqs, _, zxx = sp_signal.stft(
        x_pe,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=256,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx)
    pwr = mag * mag
    mel_pwr = _MEL_FB_16 @ pwr  # [16, T_stft]
    mel_log = np.log(mel_pwr + 1e-6)
    mel_grid = _resample_time_2d(mel_log, SPEC_W)  # [16, 16]

    delta_grid = np.zeros_like(mel_grid)
    delta_grid[:, 1:-1] = 0.5 * (mel_grid[:, 2:] - mel_grid[:, :-2])
    delta_grid[:, 0] = mel_grid[:, 1] - mel_grid[:, 0]
    delta_grid[:, -1] = mel_grid[:, -1] - mel_grid[:, -2]

    spec_2d = np.stack([mel_grid, delta_grid], axis=0).astype(np.float32).reshape(SPEC_DIM)

    # --- Block 2: 1D Temporal Frame Sequence (16 steps x 10 features = 160) ---
    n_act = len(x_u)
    win_len = max(128, min(512, int(round(n_act / 6.0))))
    if n_act < win_len:
        x_pad = np.pad(x_u, (0, win_len - n_act))
    else:
        x_pad = x_u
    centers = np.linspace(win_len // 2, len(x_pad) - win_len // 2, SEQ_STEPS)
    hann_w = np.hanning(win_len)
    nfft_seq = 256
    seq_freqs = np.fft.rfftfreq(nfft_seq, d=1.0 / sr)
    band_masks = [
        (seq_freqs >= _SUBBAND_EDGES_HZ[b]) & (seq_freqs < _SUBBAND_EDGES_HZ[b + 1])
        for b in range(6)
    ]

    seq_1d = np.zeros((SEQ_STEPS, SEQ_FRAME_DIM), dtype=np.float32)
    prev_log_e = 0.0
    for t_idx, c in enumerate(centers):
        i0 = int(round(c)) - win_len // 2
        i0 = max(0, min(len(x_pad) - win_len, i0))
        seg = x_pad[i0 : i0 + win_len]
        rms_t = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        log_e = float(np.log(rms_t + 1e-5))
        d_log_e = 0.0 if t_idx == 0 else (log_e - prev_log_e)
        prev_log_e = log_e

        zcr_t = float(np.mean(seg[:-1] * seg[1:] < 0.0))
        spec_t = np.abs(np.fft.rfft(seg * hann_w, n=nfft_seq))
        pwr_t = spec_t * spec_t
        mag_sum = float(np.sum(spec_t) + 1e-12)
        cent_t = float(np.sum(seq_freqs * spec_t) / mag_sum) / (sr * 0.5)

        seq_1d[t_idx, 0] = log_e
        seq_1d[t_idx, 1] = d_log_e
        for b_i, bm in enumerate(band_masks):
            seq_1d[t_idx, 2 + b_i] = float(np.log(np.mean(pwr_t[bm]) + 1e-6))
        seq_1d[t_idx, 8] = zcr_t
        seq_1d[t_idx, 9] = cent_t

    # --- Block 3: Global Acoustic & Spectral Statistics (24D) ---
    # Use STFT of un-pre-emphasized x_u for true physical spectral shape
    _, _, zxx_u = sp_signal.stft(
        x_u,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=256,
        boundary="zeros",
        padded=True,
    )
    mag_u = np.abs(zxx_u) + 1e-12
    pwr_u = mag_u * mag_u
    nyq = sr * 0.5

    mag_col_sum = np.sum(mag_u, axis=0)
    centroid_f = (freqs[:, None] * mag_u).sum(axis=0) / mag_col_sum
    bw_f = np.sqrt(np.sum(((freqs[:, None] - centroid_f[None, :]) ** 2) * mag_u, axis=0) / mag_col_sum)

    cum_pwr = np.cumsum(pwr_u, axis=0)
    tot_pwr = np.maximum(cum_pwr[-1:, :], 1e-12)
    roll_idx = np.argmax(cum_pwr >= 0.85 * tot_pwr, axis=0)
    rolloff_f = freqs[roll_idx]

    geo_mean = np.exp(np.mean(np.log(pwr_u + 1e-12), axis=0))
    arith_mean = np.mean(pwr_u, axis=0) + 1e-12
    flatness_f = geo_mean / arith_mean

    mag_norm = mag_u / np.maximum(np.linalg.norm(mag_u, axis=0, keepdims=True), 1e-8)
    if mag_norm.shape[1] > 1:
        flux_f = np.linalg.norm(np.diff(mag_norm, axis=1), axis=0)
    else:
        flux_f = np.zeros(1, dtype=np.float64)

    # Frame ZCR over active waveform
    zcr_frames = seq_1d[:, 8]

    # Pitch & periodicity via normalized autocorrelation on speech F0 lag window [70 Hz .. 400 Hz]
    lag_min = max(10, int(sr / 400.0))  # 20 samples
    lag_max = min(len(x_u) // 2, int(sr / 70.0))  # 114 samples
    if lag_max > lag_min + 2:
        ac_full = sp_signal.correlate(x_u, x_u, mode="full")
        ac_pos = ac_full[len(x_u) - 1 :]
        r0 = float(ac_pos[0]) + 1e-12
        ac_slice = ac_pos[lag_min : lag_max + 1] / r0
        best_rel = int(np.argmax(ac_slice))
        f0_peak_corr = float(np.clip(ac_slice[best_rel], -1.0, 1.0))
        best_lag = lag_min + best_rel
        f0_hz_norm = float((sr / float(best_lag)) / 400.0)
        # Fraction of short windows exhibiting voice-like periodicity
        voiced_hits = 0
        voiced_tot = 0
        seg_w = min(256, len(x_u))
        for st_i in range(0, max(1, len(x_u) - seg_w + 1), max(64, seg_w // 2)):
            s_win = x_u[st_i : st_i + seg_w]
            if float(np.std(s_win)) < 1e-4:
                continue
            ac_w = sp_signal.correlate(s_win, s_win, mode="full")[seg_w - 1 :]
            r0_w = float(ac_w[0]) + 1e-12
            hi_l = min(len(ac_w) - 1, lag_max)
            if hi_l > lag_min:
                pk_w = float(np.max(ac_w[lag_min : hi_l + 1]) / r0_w)
                voiced_hits += int(pk_w > 0.35)
                voiced_tot += 1
        periodicity_ratio = float(voiced_hits / max(1, voiced_tot))
    else:
        f0_peak_corr = 0.0
        f0_hz_norm = 0.0
        periodicity_ratio = 0.0

    # Higher-order waveform moments on active unit-RMS signal
    std_u = float(np.std(x_u) + 1e-8)
    z_u = (x_u - float(np.mean(x_u))) / std_u
    skewness = float(np.clip(np.mean(z_u**3), -8.0, 8.0))
    ex_kurt = float(np.mean(z_u**4) - 3.0)
    log_kurtosis = float(np.sign(ex_kurt) * np.log1p(abs(ex_kurt)))

    # Low vs High frequency energy balance
    low_m = (freqs >= 60.0) & (freqs < 1000.0)
    high_m = (freqs >= 1000.0) & (freqs <= 3800.0)
    low_e = float(np.mean(pwr_u[low_m]) + 1e-9)
    high_e = float(np.mean(pwr_u[high_m]) + 1e-9)
    low_to_high_ratio = float(np.log(low_e / high_e))

    stats = np.array(
        [
            np.log1p(raw_dur),
            active_ratio,
            np.log(raw_rms + 1e-5),
            np.log1p(crest_factor),
            clip_frac,
            float(np.mean(zcr_frames)),
            float(np.std(zcr_frames)),
            float(np.max(zcr_frames)),
            float(np.mean(centroid_f) / nyq),
            float(np.std(centroid_f) / nyq),
            float(np.mean(bw_f) / nyq),
            float(np.std(bw_f) / nyq),
            float(np.mean(rolloff_f) / nyq),
            float(np.std(rolloff_f) / nyq),
            float(np.mean(flatness_f)),
            float(np.std(flatness_f)),
            float(np.mean(flux_f)),
            float(np.std(flux_f)),
            f0_peak_corr,
            f0_hz_norm,
            periodicity_ratio,
            skewness,
            log_kurtosis,
            low_to_high_ratio,
        ],
        dtype=np.float32,
    )
    assert stats.shape == (STATS_DIM,)
    return spec_2d, seq_1d, stats


def generate_ood_unknown_sounds(
    n_per_family: int = 100,
    sr: int = TARGET_SR,
    seed: int = 2026,
) -> tuple[list[np.ndarray], list[str]]:
    """Construct realistic unknown-sound OOD audio clips NEVER present in training.

    4 environmental / interference families (matched in 8 kHz sample rate and 0.30-0.85s duration):
      1. ``broadband_noise``: white, pink (1/f), brown (1/f^2), and band-limited wind/HVAC noise
      2. ``chirp_sweep``: linear, quadratic, and logarithmic frequency sweeps (150..3800 Hz)
      3. ``tonal_siren``: dual-tone alarms, FM-modulated emergency sirens, pure harmonic buzzes
      4. ``clipped_static``: hard-clipped static, impulsive crackle bursts, square-wave interference
    """
    rng = np.random.default_rng(seed)
    wavs: list[np.ndarray] = []
    cats: list[str] = []

    for i in range(n_per_family):
        dur = float(rng.uniform(0.30, 0.85))
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        amp = float(rng.uniform(0.06, 0.55))

        # 1. Broadband / colored environmental noise
        kind = i % 4
        wn = rng.standard_normal(n)
        if kind == 0:
            sig = wn
        elif kind == 1:
            # Pink 1/f noise via FFT shaping
            f = np.fft.rfftfreq(n, 1.0 / sr)
            s = np.fft.rfft(wn) / np.sqrt(np.maximum(f, 20.0))
            sig = np.fft.irfft(s, n=n)
        elif kind == 2:
            # High-frequency wind/hiss (bandpass 1800-3800 Hz)
            sos = sp_signal.butter(4, [1800.0, 3800.0], btype="bandpass", fs=sr, output="sos")
            sig = sp_signal.sosfilt(sos, wn)
        else:
            # Amplitude-modulated rain/surf broadband noise
            env = 0.5 + 0.5 * np.sin(2.0 * np.pi * rng.uniform(1.5, 6.0) * t + rng.uniform(0, 6.28))
            sig = wn * env
        sig = sig / (np.max(np.abs(sig)) + 1e-8) * amp
        wavs.append(sig.astype(np.float32))
        cats.append("broadband_noise")

        # 2. Chirp sweeps (linear / quadratic / log)
        f0 = float(rng.uniform(120.0, 1200.0))
        f1 = float(rng.uniform(1800.0, 3800.0))
        if rng.random() < 0.5:
            f0, f1 = f1, f0
        method = ["linear", "quadratic", "logarithmic"][i % 3]
        ch = sp_signal.chirp(t, f0=f0, f1=f1, t1=dur, method=method)
        ch = ch + rng.normal(0.0, 0.04, size=n)
        ch = ch / (np.max(np.abs(ch)) + 1e-8) * amp
        wavs.append(ch.astype(np.float32))
        cats.append("chirp_sweep")

        # 3. Tonal sirens / dual-tone alarms
        if i % 2 == 0:
            # FM siren
            fc = float(rng.uniform(600.0, 2200.0))
            fdev = float(rng.uniform(250.0, 900.0))
            fm = float(rng.uniform(2.5, 10.0))
            phase = 2.0 * np.pi * (fc * t + (fdev / fm) * np.sin(2.0 * np.pi * fm * t))
            sir = np.sin(phase) + 0.25 * np.sin(2.0 * phase)
        else:
            # Dual-tone DTMF / industrial alarm
            fa = float(rng.uniform(700.0, 1700.0))
            fb = float(rng.uniform(1800.0, 3500.0))
            sir = np.sin(2.0 * np.pi * fa * t) + np.sin(2.0 * np.pi * fb * t)
        sir = sir + rng.normal(0.0, 0.02, size=n)
        sir = sir / (np.max(np.abs(sir)) + 1e-8) * amp
        wavs.append(sir.astype(np.float32))
        cats.append("tonal_siren")

        # 4. Clipped static / impulse bursts / square-wave interference
        if i % 2 == 0:
            # Hard-clipped high-gain static + square pulses
            raw_s = rng.standard_normal(n) * 4.0 + 2.0 * sp_signal.square(2.0 * np.pi * rng.uniform(400.0, 2600.0) * t)
            st = np.clip(raw_s, -1.0, 1.0)
        else:
            # Sparse high-crest impulsive clicks / pops on quiet floor
            st = rng.normal(0.0, 0.015, size=n)
            n_imp = int(rng.integers(5, 25))
            pos = rng.integers(0, n, size=n_imp)
            st[pos] += rng.choice([-1.0, 1.0], size=n_imp) * rng.uniform(0.7, 1.0, size=n_imp)
        st = st / (np.max(np.abs(st)) + 1e-8) * amp
        wavs.append(st.astype(np.float32))
        cats.append("clipped_static")

    return wavs, cats


def _try_ensure_fsdd_zip(cache_dir: Path, timeout_sec: int = 20) -> Path | None:
    """Return path to cached FSDD zip, downloading with a strict timeout if absent."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "fsdd_master.zip"
    if zip_path.is_file() and zip_path.stat().st_size > 1_000_000:
        return zip_path
    try:
        req = urllib.request.Request(FSDD_URL, headers={"User-Agent": "expert-shell-showcase"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = resp.read()
        if len(data) > 1_000_000:
            zip_path.write_bytes(data)
            return zip_path
    except Exception:
        return None
    return None


def _load_fsdd_waveforms(zip_path: Path) -> list[dict[str, Any]]:
    """Read all 3,000 real human FSDD WAV recordings using stdlib ``zipfile`` + ``wave``."""
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        wav_names = sorted(n for n in zf.namelist() if n.endswith(".wav"))
        for name in wav_names:
            fname = name.rsplit("/", 1)[-1]
            stem = fname[:-4]
            parts = stem.split("_")
            if len(parts) != 3:
                continue
            digit = int(parts[0])
            speaker = parts[1]
            rec_idx = int(parts[2])
            raw_bytes = zf.read(name)
            with wave.open(io.BytesIO(raw_bytes), "rb") as w:
                sr = w.getframerate()
                sw = w.getsampwidth()
                nch = w.getnchannels()
                frames = w.readframes(w.getnframes())
            if sw == 2:
                arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                arr = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
            if nch > 1:
                arr = arr.reshape(-1, nch).mean(axis=1)
            if sr != TARGET_SR:
                n_out = max(256, int(round(len(arr) * TARGET_SR / float(sr))))
                arr = sp_signal.resample(arr, n_out).astype(np.float32)
            records.append(
                {
                    "recording_id": stem,
                    "digit": digit,
                    "speaker": speaker,
                    "rec_idx": rec_idx,
                    "wav": arr,
                }
            )
    return records


def _generate_fallback_bioacoustic_records(seed: int = 42) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministic 8-class Bio-Acoustic & Cardiac Waveform Benchmark (offline fallback only)."""
    rng = np.random.default_rng(seed)
    class_names = [
        "normal_sinus",
        "atrial_fib",
        "ventricular_tachy",
        "premature_beat",
        "harmonic_whistle",
        "fm_trill",
        "pulsed_click_train",
        "formant_grunt",
    ]
    subjects = ["subj_a", "subj_b", "subj_c", "subj_d", "subj_e", HELD_OUT_SPEAKER]
    records: list[dict[str, Any]] = []
    n_samp = int(0.60 * TARGET_SR)
    t = np.arange(n_samp, dtype=np.float64) / TARGET_SR

    for s_idx, subj in enumerate(subjects):
        subj_pitch_shift = 0.88 + 0.05 * s_idx
        for cls_id in range(len(class_names)):
            for rep in range(40):
                drift = float(rng.uniform(0.92, 1.08)) * subj_pitch_shift
                phase = float(rng.uniform(0.0, 2.0 * np.pi))
                wander = 0.15 * np.sin(2.0 * np.pi * rng.uniform(0.5, 2.2) * t + rng.uniform(0, 6.28))
                if cls_id == 0:
                    # Sinusoidal PQRST-like periodic complexes
                    sig = np.zeros_like(t)
                    hr = rng.uniform(1.1, 1.6) * drift
                    for k in range(4):
                        c = (k + 0.2 + rng.uniform(-0.02, 0.02)) / hr
                        sig += 0.25 * np.exp(-((t - (c - 0.08)) / 0.02) ** 2)
                        sig += 1.0 * np.exp(-((t - c) / 0.008) ** 2) - 0.3 * np.exp(-((t - (c + 0.015)) / 0.008) ** 2)
                        sig += 0.35 * np.exp(-((t - (c + 0.12)) / 0.03) ** 2)
                elif cls_id == 1:
                    # Irregularly irregular rhythm + fibrillatory baseline
                    sig = 0.2 * np.sin(2 * np.pi * rng.uniform(5.5, 9.0) * t + phase)
                    pos = np.cumsum(rng.uniform(0.09, 0.24, size=6))
                    for c in pos:
                        sig += 0.9 * np.exp(-((t - c) / 0.009) ** 2)
                elif cls_id == 2:
                    # Wide fast ventricular complexes
                    f = rng.uniform(3.2, 4.8) * drift
                    sig = sp_signal.sawtooth(2 * np.pi * f * t + phase, width=0.35)
                    sos = sp_signal.butter(3, 600.0, btype="low", fs=TARGET_SR, output="sos")
                    sig = sp_signal.sosfilt(sos, sig)
                elif cls_id == 3:
                    # Normal + early broad premature complex
                    sig = np.zeros_like(t)
                    for c, w, a in [(0.15, 0.008, 1.0), (0.28, 0.025, -1.2), (0.50, 0.008, 1.0)]:
                        c2 = c + rng.uniform(-0.02, 0.02)
                        sig += a * np.exp(-((t - c2) / w) ** 2)
                elif cls_id == 4:
                    f0 = rng.uniform(450.0, 950.0) * drift
                    env = np.exp(-((t - 0.30) / rng.uniform(0.10, 0.18)) ** 2)
                    sig = env * (np.sin(2 * np.pi * f0 * t + phase) + 0.45 * np.sin(4 * np.pi * f0 * t))
                elif cls_id == 5:
                    f0 = rng.uniform(500.0, 1200.0) * drift
                    fm = rng.uniform(12.0, 28.0)
                    sig = np.sin(2 * np.pi * (f0 * t + 120.0 / fm * np.sin(2 * np.pi * fm * t)) + phase)
                elif cls_id == 6:
                    sig = np.zeros_like(t)
                    rate = rng.uniform(14.0, 26.0) * drift
                    for k in range(int(rate * 0.6)):
                        c = (k + 0.5) / rate + rng.uniform(-0.004, 0.004)
                        sig += np.exp(-((t - c) / 0.0025) ** 2) * np.sin(2 * np.pi * 1600.0 * (t - c))
                else:
                    # Low formant-filtered grunt
                    f0 = rng.uniform(110.0, 220.0) * drift
                    src = sum(np.sin(2 * np.pi * h * f0 * t + phase) / h for h in range(1, 8))
                    sos = sp_signal.butter(4, [250.0, 1100.0], btype="bandpass", fs=TARGET_SR, output="sos")
                    sig = sp_signal.sosfilt(sos, src)

                snr_noise = rng.normal(0.0, rng.uniform(0.20, 0.45), size=n_samp)
                wav = sig + wander + snr_noise
                wav = wav / (np.max(np.abs(wav)) + 1e-8) * rng.uniform(0.2, 0.7)
                records.append(
                    {
                        "recording_id": f"{cls_id}_{subj}_{rep}",
                        "digit": cls_id,
                        "speaker": subj,
                        "rec_idx": rep,
                        "wav": wav.astype(np.float32),
                    }
                )
    return records, class_names


def load_or_build_signal_bundle(
    cache_dir: str | Path,
    *,
    seed: int = 42,
    force_rebuild: bool = False,
) -> SignalBundle:
    """Build or load cached, strictly zero-leakage multi-view signal dataset bundle."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_npz = cdir / "signal_features_v1.npz"

    if cache_npz.is_file() and not force_rebuild:
        with np.load(cache_npz, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"].item()))
            return SignalBundle(
                dataset_name=str(meta["dataset_name"]),
                dataset_source=str(meta["dataset_source"]),
                class_names=list(meta["class_names"]),
                num_classes=int(meta["num_classes"]),
                sample_rate=int(meta["sample_rate"]),
                X_flat=np.asarray(d["X_flat"], dtype=np.float32),
                X_spec=np.asarray(d["X_spec"], dtype=np.float32),
                X_seq=np.asarray(d["X_seq"], dtype=np.float32),
                X_stats=np.asarray(d["X_stats"], dtype=np.float32),
                y=np.asarray(d["y"], dtype=np.int64),
                split=np.asarray(d["split"], dtype=str),
                speaker=np.asarray(d["speaker"], dtype=str),
                recording_id=np.asarray(d["recording_id"], dtype=str),
                X_ood_flat=np.asarray(d["X_ood_flat"], dtype=np.float32),
                X_ood_spec=np.asarray(d["X_ood_spec"], dtype=np.float32),
                X_ood_seq=np.asarray(d["X_ood_seq"], dtype=np.float32),
                X_ood_stats=np.asarray(d["X_ood_stats"], dtype=np.float32),
                ood_category=np.asarray(d["ood_category"], dtype=str),
                spec_mean=np.asarray(d["spec_mean"], dtype=np.float32),
                spec_std=np.asarray(d["spec_std"], dtype=np.float32),
                meta=meta,
            )

    t0 = time.perf_counter()
    zip_path = _try_ensure_fsdd_zip(cdir, timeout_sec=20)
    if zip_path is not None:
        records = _load_fsdd_waveforms(zip_path)
        dataset_name = "FSDD (Free Spoken Digit Dataset)"
        dataset_source = FSDD_URL
        class_names = [str(i) for i in range(10)]
    else:
        records, class_names = _generate_fallback_bioacoustic_records(seed=seed)
        dataset_name = "Deterministic Bio-Acoustic & Cardiac Waveform Benchmark (Offline Fallback)"
        dataset_source = "scipy.signal deterministic generator"

    num_classes = len(class_names)
    n = len(records)
    raw_spec = np.empty((n, SPEC_DIM), dtype=np.float32)
    raw_seq = np.empty((n, SEQ_STEPS, SEQ_FRAME_DIM), dtype=np.float32)
    raw_stats = np.empty((n, STATS_DIM), dtype=np.float32)
    y = np.empty((n,), dtype=np.int64)
    speakers = np.empty((n,), dtype=object)
    rec_ids = np.empty((n,), dtype=object)

    for idx, rec in enumerate(records):
        sp, sq, st = extract_signal_features(rec["wav"], sr=TARGET_SR)
        raw_spec[idx] = sp
        raw_seq[idx] = sq
        raw_stats[idx] = st
        y[idx] = int(rec["digit"])
        speakers[idx] = str(rec["speaker"])
        rec_ids[idx] = str(rec["recording_id"])

    speakers_arr = np.asarray(speakers, dtype=str)
    rec_ids_arr = np.asarray(rec_ids, dtype=str)

    # --- Strict leak-free split assignment ---
    # 1. Held-out speaker -> test_unseen_speaker (0% speaker overlap with train/val!)
    # 2. Remaining 5 speakers -> stratified per (speaker, class) cell: 70% train / 14% val / 16% test_in_dist
    rng = np.random.default_rng(seed)
    split = np.full((n,), "", dtype="<U24")
    unseen_mask = speakers_arr == HELD_OUT_SPEAKER
    split[unseen_mask] = "test_unseen_speaker"

    seen_speakers = sorted(set(speakers_arr[~unseen_mask].tolist()))
    for spk in seen_speakers:
        for cls_id in range(num_classes):
            cell_idx = np.flatnonzero((speakers_arr == spk) & (y == cls_id))
            perm = rng.permutation(cell_idx)
            m = len(perm)
            n_tr = int(round(0.70 * m))
            n_va = int(round(0.14 * m))
            split[perm[:n_tr]] = "train"
            split[perm[n_tr : n_tr + n_va]] = "val"
            split[perm[n_tr + n_va :]] = "test_in_dist"

    assert bool(np.all(split != "")), "Unassigned split rows detected"

    # Verify strict zero-leakage invariants
    tr_ids = set(rec_ids_arr[split == "train"].tolist())
    va_ids = set(rec_ids_arr[split == "val"].tolist())
    ti_ids = set(rec_ids_arr[split == "test_in_dist"].tolist())
    tu_ids = set(rec_ids_arr[split == "test_unseen_speaker"].tolist())
    assert len(tr_ids & va_ids) == 0
    assert len(tr_ids & ti_ids) == 0
    assert len(va_ids & ti_ids) == 0
    assert len(set(speakers_arr[split == "train"].tolist()) & {HELD_OUT_SPEAKER}) == 0
    assert len(set(speakers_arr[split == "val"].tolist()) & {HELD_OUT_SPEAKER}) == 0

    # --- Build OOD unknown-sound test clips (400 clips across 4 non-speech families) ---
    ood_wavs, ood_cats = generate_ood_unknown_sounds(n_per_family=100, sr=TARGET_SR, seed=seed + 1000)
    n_ood = len(ood_wavs)
    ood_spec_raw = np.empty((n_ood, SPEC_DIM), dtype=np.float32)
    ood_seq = np.empty((n_ood, SEQ_STEPS, SEQ_FRAME_DIM), dtype=np.float32)
    ood_stats = np.empty((n_ood, STATS_DIM), dtype=np.float32)
    for idx, wav in enumerate(ood_wavs):
        sp, sq, st = extract_signal_features(wav, sr=TARGET_SR)
        ood_spec_raw[idx] = sp
        ood_seq[idx] = sq
        ood_stats[idx] = st

    # --- Strict TRAIN-ONLY standardization for 2D spectrogram (zero leakage!) ---
    # Per (channel, mel_bin) statistics fit strictly on train split; preserves time-axis dynamics
    # while centering bidir_cnn inputs and balancing compute_input_norm_dist across all 3 blocks.
    tr_mask = split == "train"
    tr_spec_4d = raw_spec[tr_mask].reshape(-1, SPEC_CH, SPEC_H, SPEC_W)
    ch_freq_mean = tr_spec_4d.mean(axis=(0, 3), keepdims=True)  # [1, 2, 16, 1]
    ch_freq_std = np.maximum(tr_spec_4d.std(axis=(0, 3), keepdims=True), 1e-4)

    spec_mean = np.broadcast_to(ch_freq_mean, (1, SPEC_CH, SPEC_H, SPEC_W)).reshape(SPEC_DIM).astype(np.float32)
    spec_std = np.broadcast_to(ch_freq_std, (1, SPEC_CH, SPEC_H, SPEC_W)).reshape(SPEC_DIM).astype(np.float32)

    X_spec = np.clip((raw_spec - spec_mean) / spec_std, -12.0, 12.0).astype(np.float32)
    X_ood_spec = np.clip((ood_spec_raw - spec_mean) / spec_std, -12.0, 12.0).astype(np.float32)

    X_flat = np.concatenate([X_spec, raw_seq.reshape(n, SEQ_DIM), raw_stats], axis=1).astype(np.float32)
    X_ood_flat = np.concatenate([X_ood_spec, ood_seq.reshape(n_ood, SEQ_DIM), ood_stats], axis=1).astype(np.float32)
    ood_cat_arr = np.asarray(ood_cats, dtype=str)

    split_counts = {str(k): int(np.sum(split == k)) for k in ("train", "val", "test_in_dist", "test_unseen_speaker")}
    ood_counts = {str(k): int(np.sum(ood_cat_arr == k)) for k in sorted(set(ood_cats))}
    meta = {
        "dataset_name": dataset_name,
        "dataset_source": dataset_source,
        "class_names": class_names,
        "num_classes": num_classes,
        "sample_rate": TARGET_SR,
        "held_out_speaker": HELD_OUT_SPEAKER,
        "seen_speakers": seen_speakers,
        "split_counts": split_counts,
        "ood_counts": ood_counts,
        "feature_blocks": {
            "spec_2d": SPEC_DIM,
            "seq_1d": SEQ_DIM,
            "acoustic_stats": STATS_DIM,
            "total_flat": TOTAL_FLAT_DIM,
            "seq_shape": [SEQ_STEPS, SEQ_FRAME_DIM],
            "spec_shape": [SPEC_CH, SPEC_H, SPEC_W],
        },
        "extract_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
    }

    np.savez_compressed(
        cache_npz,
        X_flat=X_flat,
        X_spec=X_spec,
        X_seq=raw_seq,
        X_stats=raw_stats,
        y=y,
        split=split,
        speaker=speakers_arr,
        recording_id=rec_ids_arr,
        X_ood_flat=X_ood_flat,
        X_ood_spec=X_ood_spec,
        X_ood_seq=ood_seq,
        X_ood_stats=ood_stats,
        ood_category=ood_cat_arr,
        spec_mean=spec_mean,
        spec_std=spec_std,
        meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )

    return SignalBundle(
        dataset_name=dataset_name,
        dataset_source=dataset_source,
        class_names=class_names,
        num_classes=num_classes,
        sample_rate=TARGET_SR,
        X_flat=X_flat,
        X_spec=X_spec,
        X_seq=raw_seq,
        X_stats=raw_stats,
        y=y,
        split=split,
        speaker=speakers_arr,
        recording_id=rec_ids_arr,
        X_ood_flat=X_ood_flat,
        X_ood_spec=X_ood_spec,
        X_ood_seq=ood_seq,
        X_ood_stats=ood_stats,
        ood_category=ood_cat_arr,
        spec_mean=spec_mean,
        spec_std=spec_std,
        meta=meta,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    bundle = load_or_build_signal_bundle(root / "artifacts" / "showcases" / "signal_classification")
    print(json.dumps(bundle.meta, indent=2, ensure_ascii=False))
