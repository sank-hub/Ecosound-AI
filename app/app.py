"""EcoSound AI - self-supervised ecological soundscape change monitoring.

Pipeline (verified against the thesis embeddings, see "Reports & validation"):
  raw audio -> mono -> 16 kHz -> 5 s segments (last one zero-padded)
  -> BEATs_iter3 (self-supervised, never fine-tuned) .extract_features(raw waveform)[0]
  -> mean over time -> 768-D segment embedding -> mean over segments = recording embedding
  -> mean over recordings of a site-date = site-date embedding (thesis unit of analysis)
Two separate, unsupervised thesis models are then applied (never mixed):
  * change detection : feature `daily_change_rate` = cosine distance / days between site-dates
  * generalization   : 768-D |difference| of site-date embeddings, IsolationForest score_samples
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import os
import json
import re
import sys
import traceback
from pathlib import Path

import joblib
import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
import torch

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models"
T = M / "Temporal_Aggregation"
G = M / "Generalization_Evaluation"
BEATS_DIR = ROOT / "src" / "embeddings" / "beats_official"
CHANGE_PATH = M / "ecological_change_detection_model.pkl"
GEN_PATH = G / "generalization_model.joblib"
BEATS_PATH = M / "BEATs_iter3.pt"
THESIS_AUDIO = Path(os.environ.get("ECOSOUND_REFERENCE_AUDIO", r"D:\Thesis data\train_soundscapes"))

# --------------------------------------------------------------------------- constants
SR = 16000                 # BEATs input rate (thesis: librosa.resample -> 16 kHz)
SEG_S = 5                  # thesis segment length
SEG = SR * SEG_S
BATCH = 4
EMB_DIM = 768
N_FFT, HOP = 1024, 320     # 64 ms window, 20 ms hop for display/analysis
MIN_RECORDINGS_PER_DATE = 4   # thesis recording-balanced evaluation threshold
BANDS = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0)]

# palette
BG, SURFACE, SURFACE2, BORDER = "#0b1512", "#12221a", "#16291f", "#27413166"
TXT, MUTED, AXIS = "#dbe9e0", "#8fa699", "#4a6556"
GREEN, GREEN_L, AMBER, BLUE, RED = "#5fbf8a", "#a8dcbd", "#e8a54b", "#4c9fd0", "#e07a5f"
FONT = "Inter, 'Segoe UI', Aptos, Arial, sans-serif"
SEQ = [[0, "#0b1512"], [0.25, "#16402e"], [0.55, "#2f7a54"], [0.8, "#8fc79b"], [1, "#f1f7e8"]]
DIV = [[0, BLUE], [0.5, "#101c17"], [1, AMBER]]
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}

FEATURE_INFO = {
    "RMS energy": ("Average signal strength, a proxy for overall loudness. It also depends on recorder gain and distance to sound sources.",
                   "louder overall", "quieter overall"),
    "Spectral centroid (Hz)": ("The 'centre of mass' of the spectrum. Higher values mean a brighter sound with more energy at high frequencies.",
                               "shifted toward higher frequencies", "shifted toward lower frequencies"),
    "Spectral bandwidth (Hz)": ("How widely the energy is spread around the centroid.",
                                "spread over a wider range of frequencies", "concentrated in a narrower range of frequencies"),
    "Spectral rolloff (Hz)": ("The frequency below which 85% of the spectral energy lies, a measure of the upper edge of the sound.",
                              "pushed toward higher frequencies", "pulled toward lower frequencies"),
    "Zero-crossing rate": ("How often the waveform crosses zero. It rises with noisy or high-frequency content.",
                           "noisier or higher-pitched", "smoother or lower-pitched"),
    "Spectral flatness": ("How noise-like (close to 1) versus tonal (close to 0) the spectrum is.",
                          "more noise-like (less tonal)", "more tonal (less noise-like)"),
}
FEATURES = list(FEATURE_INFO)


# --------------------------------------------------------------------------- styling
CSS = """
<style>
html, body, [class*="css"] {font-family: Inter, 'Segoe UI', Aptos, Arial, sans-serif;}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1480px;}
[data-testid="stAppViewContainer"] {background: #0b1512;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #0f1d17; border-right: 1px solid #1d3327;}
h1, h2, h3, h4 {color: #e9f4ec; letter-spacing: -0.015em; font-weight: 600;}
h1 {font-size: 1.9rem;} h2 {font-size: 1.35rem;} h3 {font-size: 1.12rem;} h4 {font-size: 1rem;}
p, label, li, [data-testid="stMarkdownContainer"] {color: #d3e3d9;}
.muted {color: #8fa699; font-size: 0.88rem;}
[data-testid="stMetric"] {background: #12221a; padding: 14px 16px; border-radius: 12px;}
[data-testid="stMetricLabel"] p {color: #9db5a6; font-size: 0.82rem;}
[data-testid="stMetricValue"] {color: #f1f7f2; font-size: 1.5rem;}
div[data-testid="stAudio"] {background: #12221a; border-radius: 12px; padding: 8px;}
.card {background: #12221a; border-radius: 14px; padding: 18px 22px; margin: 6px 0 14px 0;}
.card h4 {margin: 0 0 6px 0; color: #e9f4ec;}
.card p, .card li {color: #d3e3d9; line-height: 1.55; font-size: 0.95rem; margin: 0 0 8px 0;}
.card ul {margin: 4px 0 6px 18px; padding: 0;}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 10px 0;}
.chip {border-radius: 999px; padding: 5px 14px; font-size: 0.88rem; border: 1px solid #2c4a3a; background: #12221a; color: #d3e3d9;}
.chip b {color: #e9f4ec;} .chip.ok {border-color: #3f8f63;} .chip.warn {border-color: #c9953f;} .chip.alert {border-color: #c9644f;}
.interp {background: linear-gradient(180deg, #143023 0%, #12221a 100%); border-left: 3px solid #5fbf8a;}
.tag {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; margin-right: 6px;
      background: #1c3a2b; color: #a8dcbd;}
.tag.warn {background: #3f3118; color: #e8c27a;} .tag.alert {background: #43251c; color: #f0a48f;}
.meta {color: #9db5a6; font-size: 0.85rem; line-height: 1.5;}
hr {border-color: #1d3327;}
button[kind="primary"] {border-radius: 10px;}
[data-baseweb="tab-list"] {gap: 6px;}
</style>
"""


def style(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=TXT), height=height,
        margin=dict(l=58, r=26, t=52, b=50),
        title=dict(text=title, font=dict(size=15, color="#e9f4ec"), x=0, xanchor="left") if title else None,
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=11)),
        hoverlabel=dict(bgcolor="#14251d", font_size=12, bordercolor="#2c4a3a"),
    )
    for ax in (fig.update_xaxes, fig.update_yaxes):
        ax(showgrid=False, zeroline=False, showline=True, linecolor=AXIS, ticks="outside", tickcolor=AXIS,
           title_font=dict(size=12), tickfont=dict(size=11))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


def card(inner: str, cls: str = "") -> None:
    st.markdown(f"<div class='card {cls}'>{inner}</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- assets
@st.cache_resource(show_spinner="Loading BEATs and models...")
def load_models() -> dict:
    out = {"beats": None, "change": None, "gen": None, "errors": []}
    try:
        out["change"] = joblib.load(CHANGE_PATH)
        assert isinstance(out["change"], dict) and "model" in out["change"], "unexpected change-model artifact"
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"Change model: {type(e).__name__}: {e}")
    try:
        out["gen"] = joblib.load(GEN_PATH)
        assert isinstance(out["gen"], dict) and "model" in out["gen"], "unexpected generalization artifact"
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"Generalization model: {type(e).__name__}: {e}")
    try:
        if str(BEATS_DIR) not in sys.path:
            sys.path.insert(0, str(BEATS_DIR))
        from BEATs import BEATs, BEATsConfig  # official implementation shipped in src/
        ckpt = torch.load(BEATS_PATH, map_location="cpu", weights_only=False)
        net = BEATs(BEATsConfig(ckpt["cfg"]))
        net.load_state_dict(ckpt["model"])
        net.eval()
        out["beats"] = net
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"BEATs: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    return out


@st.cache_data(show_spinner=False)
def load_history() -> dict:
    """Thesis site-date arrays. Rows of the arrays are addressed ONLY through `emb_idx`."""
    site = pd.read_csv(T / "site_date_metadata.csv", parse_dates=["recording_date"])
    mean = np.load(T / "site_date_mean_embeddings.npy")
    std = np.load(T / "site_date_std_embeddings.npy")
    if not (len(site) == len(mean) == len(std)):
        raise ValueError(f"Alignment error: metadata {len(site)}, mean {len(mean)}, std {len(std)}")
    site["emb_idx"] = np.arange(len(site))
    recmeta = pd.read_csv(T / "recording_metadata.csv")
    rec = np.load(T / "recording_embeddings.npy")
    if len(recmeta) != len(rec):
        raise ValueError("Recording metadata and recording embeddings are misaligned.")
    return {"site": site, "mean": mean, "std": std, "recmeta": recmeta, "rec": rec}


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def gap_bucket(days: float | None) -> str:
    if days is None or pd.isna(days):
        return "any gap"
    d = abs(int(days))
    return "same day" if d == 0 else "1 day" if d == 1 else "2-7 days" if d <= 7 else "over 7 days"


@st.cache_data(show_spinner="Building reference distributions...")
def build_reference() -> dict:
    """Empirical null: cosine distance between SINGLE thesis recordings of the same site, by day gap.
    Also leave-site-out nearest-neighbour distance (how far a recording is from any other site's)."""
    h = load_history()
    meta, rec = h["recmeta"], h["rec"]
    rn = rec / np.linalg.norm(rec, axis=1, keepdims=True)
    days = pd.to_datetime(meta["recording_date"]).values.astype("datetime64[D]").astype(np.int64)
    parts: dict[str, list] = {k: [] for k in ["same day", "1 day", "2-7 days", "over 7 days"]}
    for _, idx in meta.groupby("site_id").indices.items():
        sub = rn[idx]
        dist = 1.0 - sub @ sub.T
        gap = np.abs(days[idx][:, None] - days[idx][None, :])
        iu = np.triu_indices(len(idx), 1)
        d, g = dist[iu], gap[iu]
        parts["same day"].append(d[g == 0]); parts["1 day"].append(d[g == 1])
        parts["2-7 days"].append(d[(g >= 2) & (g <= 7)]); parts["over 7 days"].append(d[g > 7])
    ref = {k: np.sort(np.concatenate(v)) for k, v in parts.items()}
    ref["any gap"] = np.sort(np.concatenate(list(ref.values())))
    rng = np.random.default_rng(0)
    sample = rng.choice(len(rn), size=min(1500, len(rn)), replace=False)
    sims = rn[sample] @ rn.T
    sites = meta["site_id"].to_numpy(dtype=object)
    sims[sites[sample][:, None] == sites[None, :]] = -np.inf
    nn = np.sort(1.0 - sims.max(axis=1))
    return {"pairs": ref, "nn": nn, "unit": rn}


def percentile_of(sorted_arr: np.ndarray, value: float) -> float:
    return float(np.searchsorted(sorted_arr, value, side="right") / len(sorted_arr) * 100.0)


@st.cache_data(show_spinner=False)
def historical_changes() -> pd.DataFrame:
    """Re-derive thesis change_df from site-date embeddings (same procedure as notebook 04)."""
    h, models = load_history(), load_models()
    site, mean = h["site"].sort_values(["site_id", "recording_date"]), h["mean"]
    rows = []
    for sid, g in site.groupby("site_id", sort=True):
        idx, dates, n = g["emb_idx"].values, g["recording_date"].values, g["num_recordings"].values
        if len(idx) < 2:
            continue
        a, b = mean[idx[:-1]].astype(np.float64), mean[idx[1:]].astype(np.float64)
        cos = 1.0 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        gaps = (dates[1:] - dates[:-1]).astype("timedelta64[D]").astype(int)
        for i in range(len(cos)):
            rows.append({"site_id": sid, "previous_date": pd.Timestamp(dates[i]), "current_date": pd.Timestamp(dates[i + 1]),
                         "days_between": int(gaps[i]), "cosine_distance": float(cos[i]),
                         "previous_recordings": int(n[i]), "current_recordings": int(n[i + 1]),
                         "prev_idx": int(idx[i]), "curr_idx": int(idx[i + 1])})
    df = pd.DataFrame(rows)
    df["daily_change_rate"] = df["cosine_distance"] / df["days_between"]
    df["avg_recordings"] = (df["previous_recordings"] + df["current_recordings"]) / 2
    cm = models["change"]
    if cm is not None:
        X = df[["daily_change_rate"]]
        df["anomaly_label"] = cm["model"].predict(X)
        df["anomaly_score"] = cm["model"].decision_function(X)
        df["high_change_flag"] = (df["daily_change_rate"] >= float(cm["threshold"])).astype(int)
    return df


# --------------------------------------------------------------------------- audio + BEATs
def decode_audio(data: bytes, max_seconds: float) -> dict:
    """Decode WAV/FLAC/OGG exactly like the thesis (mono mean, librosa.resample to 16 kHz, float32)."""
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float64")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Could not decode this file as WAV/FLAC/OGG ({e}).") from e
    if y.ndim == 2:
        y = y.mean(axis=1)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Audio is empty or contains NaN/Inf samples.")
    native_s = len(y) / sr
    y = y[: int(max_seconds * sr)]
    if len(y) / sr < 1.0:
        raise ValueError("Audio must be at least 1 second long.")
    y16 = y.astype(np.float32) if sr == SR else librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR)
    warns = []
    if sr < SR:
        warns.append(f"Native sample rate is {sr} Hz; content above {sr // 2} Hz is absent.")
    if native_s > max_seconds:
        warns.append(f"Only the first {max_seconds:.0f} s of {native_s:.0f} s were analysed.")
    if float(np.sqrt(np.mean(y16 ** 2))) < 1e-6:
        warns.append("Recording is (almost) silent; results are not meaningful.")
    return {"audio": y16.astype(np.float32), "native_sr": int(sr), "native_s": float(native_s),
            "analysed_s": len(y16) / SR, "warnings": warns}


def embed_waveform(net, y16: np.ndarray) -> np.ndarray:
    """Segment embeddings (n, 768) with the thesis procedure (notebook 'audio processing')."""
    segs = []
    for s in range(0, len(y16), SEG):
        c = y16[s: s + SEG]
        if len(c) < SR and s > 0:       # drop sub-second trailing remainder (does not occur in 60 s thesis files)
            continue
        segs.append(np.pad(c, (0, SEG - len(c))) if len(c) < SEG else c)
    if not segs:
        raise ValueError("No usable 5-second segments.")
    out = []
    with torch.inference_mode():
        for i in range(0, len(segs), BATCH):
            batch = torch.from_numpy(np.stack(segs[i: i + BATCH])).float()
            if batch.ndim != 2 or batch.shape[1] != SEG:
                raise ValueError(f"Expected (B, {SEG}) raw waveforms, got {tuple(batch.shape)}")
            feats = net.extract_features(batch)[0]          # (B, tokens, 768); fbank is computed inside BEATs
            if feats.ndim != 3 or feats.shape[-1] != EMB_DIM:
                raise ValueError(f"Unexpected BEATs output {tuple(feats.shape)}")
            out.append(feats.mean(dim=1).numpy())
    emb = np.concatenate(out).astype(np.float32)
    if not np.isfinite(emb).all():
        raise ValueError("BEATs produced non-finite values.")
    return emb


def acoustic_features(y: np.ndarray) -> dict:
    f = {
        "RMS energy": float(librosa.feature.rms(y=y).mean()),
        "Spectral centroid (Hz)": float(librosa.feature.spectral_centroid(y=y, sr=SR).mean()),
        "Spectral bandwidth (Hz)": float(librosa.feature.spectral_bandwidth(y=y, sr=SR).mean()),
        "Spectral rolloff (Hz)": float(librosa.feature.spectral_rolloff(y=y, sr=SR, roll_percent=0.85).mean()),
        "Zero-crossing rate": float(librosa.feature.zero_crossing_rate(y).mean()),
        "Spectral flatness": float(librosa.feature.spectral_flatness(y=y).mean()),
    }
    f["Duration (s)"] = len(y) / SR
    return f


def process_file(net, data: bytes, max_seconds: float) -> dict:
    base = decode_audio(data, max_seconds)
    base["emb"] = embed_waveform(net, base["audio"])
    base["features"] = acoustic_features(base["audio"])
    return base


# --------------------------------------------------------------------------- spectral comparison
def _pool_time(m: np.ndarray, max_cols: int = 400) -> tuple[np.ndarray, int]:
    f = int(np.ceil(m.shape[1] / max_cols))
    if f <= 1:
        return m, 1
    n = (m.shape[1] // f) * f
    return m[:, :n].reshape(m.shape[0], n // f, f).mean(axis=2), f


def spectral_comparison(ya: np.ndarray, yb: np.ndarray) -> dict:
    sa = np.abs(librosa.stft(ya, n_fft=N_FFT, hop_length=HOP))
    sb = np.abs(librosa.stft(yb, n_fft=N_FFT, hop_length=HOP))
    dba, dbb = 20 * np.log10(sa + 1e-10), 20 * np.log10(sb + 1e-10)
    ref = max(dba.max(), dbb.max())                      # one common reference for A and B
    a, b = np.clip(dba - ref, -80, 0), np.clip(dbb - ref, -80, 0)
    n = min(a.shape[1], b.shape[1])
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT) / 1000.0
    nb = 512                                              # keep 0-8 kHz bins, pool x2 in frequency
    def pf(x):  # frequency pooling
        return x[:nb].reshape(nb // 2, 2, -1).mean(axis=1)
    fc = freqs[:nb].reshape(nb // 2, 2).mean(axis=1)
    A, fa = _pool_time(pf(a)); B, _ = _pool_time(pf(b)); Dm, _ = _pool_time(pf(b[:, :n] - a[:, :n]))
    A, B, Dm = np.round(A, 1), np.round(B, 1), np.round(Dm, 1)
    secs = lambda m: np.arange(m.shape[1]) * (HOP / SR) * fa + HOP / SR * fa / 2  # noqa: E731
    pa, pb = (sa ** 2).mean(axis=1), (sb ** 2).mean(axis=1)
    pref = max(pa.max(), pb.max())
    prof_a = 10 * np.log10(pa / pref + 1e-12); prof_b = 10 * np.log10(pb / pref + 1e-12)
    g = 4
    pc = freqs[:nb].reshape(nb // g, g).mean(axis=1)
    pa_s, pb_s = prof_a[:nb].reshape(nb // g, g).mean(axis=1), prof_b[:nb].reshape(nb // g, g).mean(axis=1)
    bands = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        la, lb = 10 * np.log10(pa[m].sum() + 1e-12), 10 * np.log10(pb[m].sum() + 1e-12)
        bands.append({"Band (kHz)": f"{lo:g}-{hi:g}", "Recording A (dB)": la, "Recording B (dB)": lb, "B - A (dB)": lb - la})
    def env(y):
        s = len(y) // SR
        return np.sqrt((y[: s * SR].reshape(s, SR) ** 2).mean(axis=1)) if s >= 1 else np.array([np.sqrt(np.mean(y ** 2))])
    return {"freq": fc, "t_a": secs(A), "t_b": secs(B), "t_d": secs(Dm), "A": A, "B": B, "D": Dm,
            "profile_f": pc, "profile_a": pa_s, "profile_b": pb_s, "bands": pd.DataFrame(bands),
            "env_a": env(ya), "env_b": env(yb), "overlap_s": n * HOP / SR,
            "dur_a": len(ya) / SR, "dur_b": len(yb) / SR}


def fig_spec(z, t, f, title, scale, zmin, zmax, cbar) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=z, x=t, y=f, colorscale=scale, zmin=zmin, zmax=zmax, zsmooth=False,
                               colorbar=dict(title=dict(text=cbar, font=dict(size=11)), thickness=10, len=0.85,
                                             tickfont=dict(size=10)),
                               hovertemplate="%{x:.1f} s, %{y:.2f} kHz<br>%{z:.1f} dB<extra></extra>"))
    fig.update_xaxes(title="Time since start of file (s)"); fig.update_yaxes(title="Frequency (kHz)")
    return style(fig, 330, title)


# --------------------------------------------------------------------------- records / models
FNAME = re.compile(r"^([A-Za-z]+\d+)_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")


def parse_name(name: str) -> tuple[str, pd.Timestamp | None, str]:
    stem = Path(name).stem
    m = FNAME.match(stem)
    if m:
        d = pd.Timestamp(int(m[2]), int(m[3]), int(m[4]))
        return m[1], d, f"{m[5]}:{m[6]}:{m[7]}"
    m = re.search(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})", stem)
    d = None
    if m:
        try:
            d = pd.Timestamp(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            d = None
    s = re.match(r"^([A-Za-z]+\d+)[_-]", stem)
    return (s[1] if s else ""), d, ""


def hour_of(t: str) -> float | None:
    m = re.match(r"^(\d{1,2}):(\d{2})", t or "")
    return int(m[1]) + int(m[2]) / 60 if m else None


def site_date_units(records: list[dict]) -> list[dict]:
    """Thesis unit: mean over recordings (each = mean of its segments) of one site-date."""
    groups: dict = {}
    for r in records:
        if pd.isna(r["date"]):
            continue
        groups.setdefault((r["site"], pd.Timestamp(r["date"]).normalize()), []).append(r)
    return [{"site": s, "date": d, "n": len(v), "emb": np.mean([x["mean_emb"] for x in v], axis=0),
             "names": [x["name"] for x in v]} for (s, d), v in sorted(groups.items())]


def model_outputs(models: dict, ea: np.ndarray, eb: np.ndarray, gap_days: int) -> dict:
    cm, gm = models["change"], models["gen"]
    out: dict = {"gap_days": int(gap_days), "cosine_distance": cosine_dist(ea, eb)}
    out["daily_change_rate"] = out["cosine_distance"] / max(1, abs(int(gap_days)))
    if cm is not None:
        X = pd.DataFrame({"daily_change_rate": [out["daily_change_rate"]]})
        out["change_label"] = int(cm["model"].predict(X)[0])
        out["change_score"] = float(cm["model"].decision_function(X)[0])
        out["change_threshold"] = float(cm["threshold"])
        out["high_change"] = bool(out["daily_change_rate"] >= out["change_threshold"])
    if gm is not None:
        diff = np.abs(np.asarray(eb, np.float32) - np.asarray(ea, np.float32)).reshape(1, -1)
        if diff.shape[1] != EMB_DIM:
            raise ValueError(f"Generalization model expects {EMB_DIM}-D input, got {diff.shape[1]}")
        out["gen_score"] = float(gm["model"].score_samples(diff)[0])
        out["gen_threshold"] = float(gm["threshold"])
        out["gen_unusual"] = bool(out["gen_score"] < out["gen_threshold"])
        out["diff_l2"] = float(np.linalg.norm(diff))
    return out


def analyse_pair(a: dict, b: dict, records: list[dict], models: dict, reference: dict) -> dict:
    if a["date"] is not pd.NaT and b["date"] is not pd.NaT and pd.notna(a["date"]) and pd.notna(b["date"]) and b["date"] < a["date"]:
        a, b = b, a                                   # earlier recording is always A
    res: dict = {"a": a, "b": b}
    same_site = a["site"] == b["site"]
    dates_known = pd.notna(a["date"]) and pd.notna(b["date"])
    gap = (pd.Timestamp(b["date"]) - pd.Timestamp(a["date"])).days if dates_known else None
    res.update(same_site=same_site, dates_known=dates_known, gap_days=gap)
    # recording level
    cos = cosine_dist(a["mean_emb"], b["mean_emb"])
    bucket = gap_bucket(gap) if (same_site and dates_known) else "any gap"
    res.update(rec_cosine=cos, bucket=bucket, rec_percentile=percentile_of(reference["pairs"][bucket], cos),
               ref_median=float(np.median(reference["pairs"][bucket])), ref_p95=float(np.percentile(reference["pairs"][bucket], 95)))
    # nearest thesis recording
    un = reference["unit"]
    res["nn_dist"] = [float(1 - (un @ (r["mean_emb"] / np.linalg.norm(r["mean_emb"]))).max()) for r in (a, b)]
    res["nn_pct"] = [percentile_of(reference["nn"], d) for d in res["nn_dist"]]
    # features
    rows = []
    for f in FEATURES:
        va, vb = a["features"][f], b["features"][f]
        rows.append({"Acoustic feature": f, "Recording A": va, "Recording B": vb, "Change": vb - va,
                     "Change (%)": (vb - va) / abs(va) * 100 if abs(va) > 1e-12 else np.nan})
    res["features"] = pd.DataFrame(rows)
    res["spec"] = spectral_comparison(a["audio"], b["audio"])
    # site-date level (thesis feature / models)
    res["thesis"] = None
    res["thesis_reason"] = ""
    if not same_site:
        res["thesis_reason"] = "The recordings come from different sites; the change models describe change within one site."
    elif not dates_known:
        res["thesis_reason"] = "Both recordings need a date for the temporal change models."
    elif gap == 0:
        res["thesis_reason"] = "Both recordings are from the same date; the change models compare different site-dates."
    else:
        units = {(u["site"], u["date"]): u for u in site_date_units(records)}
        ua, ub = units[(a["site"], pd.Timestamp(a["date"]).normalize())], units[(b["site"], pd.Timestamp(b["date"]).normalize())]
        out = model_outputs(models, ua["emb"], ub["emb"], gap)
        out.update(n_a=ua["n"], n_b=ub["n"], thesis_comparable=min(ua["n"], ub["n"]) >= MIN_RECORDINGS_PER_DATE)
        res["thesis"] = out
    h_a, h_b = hour_of(a.get("time", "")), hour_of(b.get("time", ""))
    res["hour_gap"] = None if h_a is None or h_b is None else min(abs(h_a - h_b), 24 - abs(h_a - h_b))
    res["interpretation"] = interpret(res)
    return res


# --------------------------------------------------------------------------- interpretation
def _tier(p: float) -> str:
    return ("no larger than is typical" if p < 50 else "moderately larger than typical" if p < 90
            else "noticeably larger than typical" if p < 97.5 else "unusually large")


def interpret(res: dict) -> dict:
    a, b, e = res["a"], res["b"], html.escape
    p, cos = res["rec_percentile"], res["rec_cosine"]
    paras: list[str] = []
    level = ("a small" if p < 50 else "a moderate" if p < 90 else "a noticeable" if p < 97.5 else "a pronounced")
    gap_txt = f" over {res['gap_days']} day(s)" if res["gap_days"] else ""
    paras.append(
        f"The self-supervised acoustic representation (BEATs) of Recording B shows <b>{level} difference</b> from Recording A{gap_txt}. "
        f"Their cosine distance is <b>{cos:.4f}</b>, which is {_tier(p)}: it exceeds <b>{p:.0f}%</b> of comparable pairs of single recordings "
        f"from the BirdCLEF 2025 reference sites (reference group: {e(res['bucket'])}; median {res['ref_median']:.4f}, 95th percentile {res['ref_p95']:.4f}).")
    ft = res["features"].dropna(subset=["Change (%)"]).assign(mag=lambda d: d["Change (%)"].abs()).sort_values("mag", ascending=False)
    notable = ft[ft["mag"] >= 10].head(3)
    if len(notable):
        parts = []
        for _, r in notable.iterrows():
            up = r["Change (%)"] > 0
            word = FEATURE_INFO[r["Acoustic feature"]][1 if up else 2]
            parts.append(f"<b>{e(r['Acoustic feature'])}</b> {'rose' if up else 'fell'} by {abs(r['Change (%)']):.0f}% ({word})")
        paras.append("The largest measured acoustic changes were: " + "; ".join(parts) + ".")
    else:
        paras.append("The six acoustic descriptors are all within 10% of each other, so the overall spectral character is similar.")
    bd = res["spec"]["bands"]
    top = bd.iloc[bd["B - A (dB)"].abs().argmax()]
    if abs(top["B - A (dB)"]) >= 2:
        paras.append(f"Band energy changed most in <b>{top['Band (kHz)']} kHz</b> ({top['B - A (dB)']:+.1f} dB, B relative to A). "
                     f"Analysis covers 0-8 kHz only, because BEATs works at 16 kHz.")
    th = res["thesis"]
    if th is not None:
        flag = ("above the high-change threshold" if th["high_change"] else "below the high-change threshold")
        lab = "flagged as an anomaly" if th["change_label"] == -1 else "not flagged as an anomaly"
        paras.append(
            f"<b>Change detection</b> (site-date level, {res['a']['site']}): daily change rate {th['daily_change_rate']:.4f} is {flag} "
            f"({th['change_threshold']:.4f}); the IsolationForest score is {th['change_score']:+.3f} ({lab}). "
            f"<b>Habitat generalization</b>: novelty score {th['gen_score']:.3f} versus threshold {th['gen_threshold']:.3f}, "
            f"so the difference pattern is {'<b>unusual</b>' if th['gen_unusual'] else 'within the range seen in training'}.")
        if not th["thesis_comparable"]:
            paras.append(f"<b>Sampling caveat:</b> the two dates contain {th['n_a']} and {th['n_b']} uploaded recording(s). In the reference data, "
                         f"days with few recordings are flagged far more often (44% vs 2% for days with many), so these model outputs are indicative only; "
                         f"at least {MIN_RECORDINGS_PER_DATE} recordings per date are needed for reliable scores.")
    else:
        paras.append(f"<b>Model scores not computed:</b> {e(res['thesis_reason'])}")
    nn = res["nn_pct"]
    if max(nn) >= 95:
        paras.append("At least one recording is unusually far from every reference recording, suggesting a habitat or recording setup that the "
                     "training data did not represent; treat model scores with extra caution.")
    cav = []
    if res["hour_gap"] is not None and res["hour_gap"] >= 3:
        cav.append(f"The recordings were made about {res['hour_gap']:.0f} hours apart in the daily cycle; normal day/night activity alone can produce differences of this kind.")
    if not res["same_site"]:
        cav.append("The recordings come from different sites, so location and time effects cannot be separated.")
    cav.append("Differences in recorder gain, weather or microphone placement can change level-based features such as RMS energy.")
    return {"paras": paras, "caveats": cav,
            "might": "Changes of this kind can accompany differences in biological activity, weather or human activity. This analysis can show that the "
                     "soundscape differs, but not which sound sources are responsible.",
            "cannot": ["Which species or sound sources are present or absent.", "Whether the habitat has degraded or recovered.",
                       "Any ecological cause. An anomaly flag is a screening signal, not a confirmed ecological event."],
            "recs": ["Listen to both recordings side by side and note audible differences.",
                     "Compare recordings from the same time of day and add more recordings per date (4 or more).",
                     "Run a validated sound-event classifier before attributing the change to birds, insects, amphibians, rain, wind or machinery.",
                     "Confirm any important finding with field verification."]}


# --------------------------------------------------------------------------- figures
def figs_for_pair(res: dict) -> dict:
    s, out = res["spec"], {}
    out["A"] = fig_spec(s["A"], s["t_a"], s["freq"], "Recording A spectrogram", SEQ, -80, 0, "dB re peak")
    out["B"] = fig_spec(s["B"], s["t_b"], s["freq"], "Recording B spectrogram", SEQ, -80, 0, "dB re peak")
    out["D"] = fig_spec(s["D"], s["t_d"], s["freq"], "Difference (B - A)", DIV, -20, 20, "Δ dB")
    fp = go.Figure()
    fp.add_scatter(x=s["profile_f"], y=s["profile_a"], name="Recording A", line=dict(color=GREEN, width=2))
    fp.add_scatter(x=s["profile_f"], y=s["profile_b"], name="Recording B", line=dict(color=AMBER, width=2))
    fp.update_xaxes(title="Frequency (kHz)"); fp.update_yaxes(title="Mean level (dB re peak)")
    out["profile"] = style(fp, 340, "Average spectral profile")
    bd = s["bands"]
    fb = go.Figure(go.Bar(x=bd["Band (kHz)"], y=bd["B - A (dB)"], marker_color=[AMBER if v > 0 else BLUE for v in bd["B - A (dB)"]],
                          hovertemplate="%{x} kHz<br>%{y:+.1f} dB<extra></extra>"))
    fb.update_xaxes(title="Frequency band (kHz)"); fb.update_yaxes(title="Level change, B - A (dB)")
    out["bands"] = style(fb, 340, "Energy change by frequency band")
    fe = go.Figure()
    fe.add_scatter(x=np.arange(len(s["env_a"])) + 0.5, y=s["env_a"], name="Recording A", line=dict(color=GREEN, width=2))
    fe.add_scatter(x=np.arange(len(s["env_b"])) + 0.5, y=s["env_b"], name="Recording B", line=dict(color=AMBER, width=2))
    fe.update_xaxes(title="Time since start of file (s)"); fe.update_yaxes(title="RMS amplitude per second")
    out["env"] = style(fe, 300, "Energy over time")
    ft = res["features"].dropna(subset=["Change (%)"])
    ff = go.Figure(go.Bar(y=ft["Acoustic feature"], x=ft["Change (%)"], orientation="h",
                          marker_color=[AMBER if v > 0 else BLUE for v in ft["Change (%)"]],
                          hovertemplate="%{y}<br>%{x:+.1f}%<extra></extra>"))
    ff.update_xaxes(title="Relative change, B versus A (%)"); ff.update_yaxes(autorange="reversed")
    out["features"] = style(ff, 330, "Acoustic feature change")
    return out


def sd_label(r: dict) -> str:
    d = "no date" if pd.isna(r["date"]) else pd.Timestamp(r["date"]).strftime("%Y-%m-%d")
    t = f" {r['time']}" if r.get("time") else ""
    return f"{r['site'] or 'Unassigned'} | {d}{t} | {r['name']}"


# --------------------------------------------------------------------------- report
def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def report_images(res: dict) -> dict:
    s = res["spec"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), constrained_layout=True)
    for axx, (z, t, name, cmap, lo, hi) in zip(ax, [(s["A"], s["t_a"], "Recording A", "YlGn", -80, 0), (s["B"], s["t_b"], "Recording B", "YlGn", -80, 0),
                                                    (s["D"], s["t_d"], "Difference (B - A)", "RdBu_r", -20, 20)]):
        im = axx.pcolormesh(t, s["freq"], z, cmap=cmap, vmin=lo, vmax=hi, shading="auto")
        axx.set_title(name); axx.set_xlabel("Time since start of file (s)"); axx.set_ylabel("Frequency (kHz)")
        fig.colorbar(im, ax=axx, label="dB" if lo == -80 else "Δ dB")
    imgs = {"spec": _b64(fig)}
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4), constrained_layout=True)
    ax[0].plot(s["profile_f"], s["profile_a"], color="#2f7a54", label="Recording A"); ax[0].plot(s["profile_f"], s["profile_b"], color="#d98a1f", label="Recording B")
    ax[0].set_xlabel("Frequency (kHz)"); ax[0].set_ylabel("Mean level (dB re peak)"); ax[0].set_title("Average spectral profile"); ax[0].legend(frameon=False)
    ft = res["features"].dropna(subset=["Change (%)"])
    ax[1].barh(ft["Acoustic feature"], ft["Change (%)"], color=["#d98a1f" if v > 0 else "#3d86b8" for v in ft["Change (%)"]])
    ax[1].invert_yaxis(); ax[1].set_xlabel("Relative change, B versus A (%)"); ax[1].set_title("Acoustic feature change")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    imgs["prof"] = _b64(fig)
    return imgs


def build_report_html(res: dict) -> str:
    e, a, b, it = html.escape, res["a"], res["b"], res["interpretation"]
    imgs = report_images(res)
    def info(r, tag):
        d = "not provided" if pd.isna(r["date"]) else pd.Timestamp(r["date"]).strftime("%Y-%m-%d")
        return (f"<tr><td><b>{tag}</b></td><td>{e(r['name'])}</td><td>{e(r['site'] or 'Unassigned')}</td><td>{d}</td><td>{e(r.get('time') or '-')}</td>"
                f"<td>{r['analysed_s']:.1f}</td><td>{len(r['emb'])}</td></tr>")
    ft = res["features"].copy()
    ftr = "".join(f"<tr><td>{e(r['Acoustic feature'])}</td><td>{r['Recording A']:.4f}</td><td>{r['Recording B']:.4f}</td><td>{r['Change (%)']:+.1f}%</td>"
                  f"<td>{e(FEATURE_INFO[r['Acoustic feature']][0])}</td></tr>" for _, r in ft.iterrows())
    th = res["thesis"]
    mrows = [("Recording-level cosine distance", f"{res['rec_cosine']:.4f}"),
             (f"Percentile among reference single-recording pairs ({res['bucket']})", f"{res['rec_percentile']:.0f}%"),
             ("Nearest reference recording distance (A, B)", f"{res['nn_dist'][0]:.4f}, {res['nn_dist'][1]:.4f}")]
    if th:
        mrows += [("Daily change rate", f"{th['daily_change_rate']:.4f}"),
                  ("High-change threshold (95th percentile of reference data)", f"{th['change_threshold']:.4f}"),
                  ("Change model IsolationForest label / score", f"{'anomaly' if th['change_label'] == -1 else 'normal'} / {th['change_score']:+.3f}"),
                  ("Generalization score / threshold / result", f"{th['gen_score']:.3f} / {th['gen_threshold']:.3f} / {'unusual' if th['gen_unusual'] else 'not unusual'}"),
                  ("Recordings per date (A, B)", f"{th['n_a']}, {th['n_b']}")]
    else:
        mrows.append(("Model scores", e(res["thesis_reason"])))
    lis = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"  # noqa: E731
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>EcoSound AI comparison report</title><style>
body{{font-family:Inter,'Segoe UI',Arial,sans-serif;color:#1b2a22;max-width:1000px;margin:32px auto;padding:0 20px;line-height:1.55}}
h1{{color:#14452f;margin-bottom:0}} h2{{color:#14452f;border-bottom:2px solid #cfe5d7;padding-bottom:4px;margin-top:30px}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}} td,th{{border-bottom:1px solid #dbe8df;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#eef6f0}} img{{max-width:100%}} .box{{background:#f2f8f4;border-left:4px solid #2f7a54;padding:10px 16px;margin:10px 0}}
.small{{color:#5b6f63;font-size:.85rem}}</style></head><body>
<h1>EcoSound AI comparison report</h1><p class="small">Self-supervised (BEATs) acoustic change screening. Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}.</p>
<h2>1. Recording information</h2><table><tr><th></th><th>File</th><th>Site</th><th>Date</th><th>Time</th><th>Seconds analysed</th><th>5 s segments</th></tr>{info(a,'A')}{info(b,'B')}</table>
<h2>2. What changed? (AI interpretation)</h2><div class="box">{''.join(f'<p>{p}</p>' for p in it['paras'])}</div>
<p><b>What this might indicate.</b> {it['might']}</p><p><b>Interpretation caveats</b></p>{lis(it['caveats'])}
<h2>3. Spectrograms</h2><img src="data:image/png;base64,{imgs['spec']}"/>
<p class="small">Both spectrograms share one dB reference. The difference panel covers the first {res['spec']['overlap_s']:.1f} s of each file (time is relative to the start of each file; clock times are not aligned). Positive values mean B has more energy than A.</p>
<h2>4. Acoustic feature differences</h2><img src="data:image/png;base64,{imgs['prof']}"/>
<table><tr><th>Feature</th><th>A</th><th>B</th><th>Change</th><th>Meaning</th></tr>{ftr}</table>
<h2>5. Model outputs</h2><table>{''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k, v in mrows)}</table>
<h2>6. Limitations</h2>{lis([html.escape(x) for x in it['cannot']])}
<p class="small">BEATs embeddings describe acoustic character, not species. The change models are unsupervised screening tools fitted on BirdCLEF 2025 soundscapes and were designed for site-date means of several recordings.</p>
<h2>7. Recommendations for further investigation</h2>{lis([html.escape(x) for x in it['recs']])}
</body></html>"""


def build_report_json(res: dict) -> dict:
    def rec(r):
        return {"file": r["name"], "site": r["site"], "date": None if pd.isna(r["date"]) else str(pd.Timestamp(r["date"]).date()),
                "time": r.get("time", ""), "seconds_analysed": r["analysed_s"], "segments": int(len(r["emb"])), "features": r["features"]}
    return {"application": "EcoSound AI", "scope": "Acoustic screening, not ecological diagnosis", "recording_a": rec(res["a"]), "recording_b": rec(res["b"]),
            "recording_level": {k: res[k] for k in ["rec_cosine", "bucket", "rec_percentile", "ref_median", "ref_p95", "nn_dist", "nn_pct"]},
            "thesis_models": res["thesis"], "thesis_models_not_applied_reason": res["thesis_reason"] or None,
            "feature_differences": res["features"].to_dict("records"), "band_differences": res["spec"]["bands"].to_dict("records"),
            "interpretation": res["interpretation"]}


# --------------------------------------------------------------------------- pages
def interp_card(res: dict) -> None:
    it = res["interpretation"]
    body = "".join(f"<p>{p}</p>" for p in it["paras"])
    body += "<p><b>What this might indicate.</b> " + it["might"] + "</p>"
    body += "<p><b>What cannot be concluded</b></p><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in it["cannot"]) + "</ul>"
    body += "<p><b>Keep in mind</b></p><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in it["caveats"]) + "</ul>"
    card("<h4>What changed? (AI interpretation)</h4>" + body, "interp")


def page_overview(models: dict, hist: dict) -> None:
    st.subheader("Overview")
    site = hist["site"]
    c = st.columns(4)
    c[0].metric("Monitoring sites", f"{site.site_id.nunique()}"); c[1].metric("Site-date observations", f"{len(site):,}")
    c[2].metric("Soundscape recordings", f"{len(hist['rec']):,}"); c[3].metric("Embedding dimensions", f"{hist['rec'].shape[1]}")
    card("<h4>How EcoSound AI works</h4><p><b>1. Self-supervised representation.</b> Each recording is converted to 16 kHz mono, cut into 5-second segments "
         "and encoded by BEATs, a transformer pre-trained with self-supervised learning on unlabelled audio. No species labels are used at any stage.</p>"
         "<p><b>2. Temporal aggregation.</b> Segment embeddings are averaged into recording embeddings, and recordings from one site and date into a site-date embedding.</p>"
         "<p><b>3. Unsupervised change models.</b> The change-detection model (IsolationForest on the daily change rate) and the habitat-generalization "
         "model (IsolationForest on the 768-D embedding difference) score how unusual a change is. They are applied separately.</p>"
         "<p><b>4. Evidence-based explanation.</b> Plain-language findings are generated only from measured acoustic features and model outputs.</p>")
    card("<h4>Scope</h4><p>EcoSound AI detects <b>acoustic change</b>. It does not identify species, and an anomaly flag is not a confirmed ecological change. "
         "Field verification remains essential.</p>")
    with st.expander("How the models were validated, and what that does not show"):
        st.markdown(
            "- **Representation.** BEATs was pre-trained with self-supervised learning on unlabelled audio (Chen et al., 2023) and is used here frozen: "
            "no fine-tuning and no species labels. The checkpoint contains no classifier head.\n"
            "- **Reproducibility.** Re-embedding reference recordings with this application reproduces the stored embeddings (cosine distance below 1e-5), "
            "and the stored change model reproduces its recorded labels on all 1,624 observations. Run the check on the *Reports & validation* page.\n"
            "- **Unseen sites.** The habitat-generalization model flagged 7.4% of observations at 12 held-out sites versus 5.1% at the 44 training sites.\n"
            "- **Sampling effort.** Dates with 3 or fewer recordings were flagged 44% of the time, against 2% for dates with more than 6, "
            "so scores from sparsely sampled dates are shown as indicative only.\n"
            "- **Alternative detectors.** Across 10 repeated site-wise splits the mean anomaly rate was 4.9% for IsolationForest, 8.8% for Local Outlier Factor "
            "and 12.4% for One-Class SVM. These are rates, not accuracies.\n"
            "- **No ground truth.** No labelled ecological events exist for these data, so results mean *acoustically unusual*, not *ecologically changed*.\n"
            "- **Site split.** No site appears in both training and testing, and the generalization model and its threshold were fitted on training sites only. "
            "Sites share the same calendar dates, so time is not held out.")
    st.markdown("Go to **Upload & compare** to analyse your own recordings.")


def page_upload(models: dict, hist: dict, dev: bool) -> None:
    st.subheader("Upload & compare")
    if models["beats"] is None:
        st.error("BEATs is unavailable. See the diagnostics in the sidebar.")
        return
    uploads = st.file_uploader("Upload two or more recordings (WAV, FLAC or OGG)", type=["wav", "flac", "ogg"], accept_multiple_files=True)
    max_s = st.number_input("Maximum seconds analysed per recording", 5, 600, 120, 5,
                            help="Embedding runs on CPU at roughly 1 s per 5 s segment. Reference recordings are 60 s.")
    if uploads:
        rows = []
        for u in uploads:
            s, d, t = parse_name(u.name)
            rows.append({"File": u.name, "Site ID": s, "Recording date": None if d is None else d.date(), "Time (HH:MM:SS, optional)": t})
        key = "meta_" + hashlib.md5("|".join(u.name for u in uploads).encode()).hexdigest()[:8]
        st.markdown("<p class='muted'>Site and date were read from file names where possible (e.g. H02_20230420_074000). Check and edit them below.</p>", unsafe_allow_html=True)
        edited = st.data_editor(pd.DataFrame(rows), key=key, hide_index=True, width="stretch", disabled=["File"],
                                column_config={"Recording date": st.column_config.DateColumn("Recording date", format="YYYY-MM-DD")})
        missing = edited[(edited["Site ID"].fillna("").str.strip() == "") | edited["Recording date"].isna()]
        if len(missing):
            st.warning("Some recordings have no site or date. They are analysed, but excluded from temporal model comparisons.")
        if st.button("Analyse recordings", type="primary", disabled=len(uploads) < 2):
            cache = st.session_state.setdefault("proc_cache", {})
            recs, bar, msg = [], st.progress(0.0), st.empty()
            for i, (u, (_, row)) in enumerate(zip(uploads, edited.iterrows())):
                msg.write(f"Embedding {u.name} ...")
                try:
                    data = u.getvalue()
                    ck = hashlib.sha1(data).hexdigest() + f"_{max_s}"
                    if ck not in cache:
                        cache[ck] = process_file(models["beats"], data, float(max_s))
                    base = cache[ck]
                    d = row["Recording date"]
                    recs.append({"id": ck[:8] + str(i), "name": u.name, "site": (row["Site ID"] or "").strip() or "Unassigned",
                                 "date": pd.NaT if pd.isna(d) else pd.Timestamp(d), "time": (row["Time (HH:MM:SS, optional)"] or "").strip(),
                                 **base, "mean_emb": base["emb"].mean(axis=0)})
                except Exception as exc:  # noqa: BLE001
                    st.error(f"{u.name}: {type(exc).__name__}: {exc}")
                    if dev:
                        with st.expander(f"Technical details - {u.name}", expanded=True):
                            st.code(traceback.format_exc())
                bar.progress((i + 1) / len(uploads))
            msg.empty()
            st.session_state["records"] = recs
            st.session_state.pop("pair_res", None)
            if len(recs) >= 2:
                st.success(f"Processed {len(recs)} recordings.")
            else:
                st.error("At least two recordings must be processed successfully.")
    records = st.session_state.get("records", [])
    if len(records) < 2:
        if not uploads:
            card("<p>Upload at least two recordings, ideally from the same site on different dates, to compare them.</p>")
        return
    records = sorted(records, key=lambda r: (r["site"], r["date"] if pd.notna(r["date"]) else pd.Timestamp.max, r["time"]))
    for r in records:
        for w in r["warnings"]:
            st.warning(f"{r['name']}: {w}")
    st.markdown("### Select recordings to compare")
    labels = {r["id"]: sd_label(r) for r in records}
    ids = list(labels)
    # default: first same-site pair
    da, db = ids[0], ids[1]
    for i, x in enumerate(records):
        for y in records[i + 1:]:
            if x["site"] == y["site"] and x["site"] != "Unassigned":
                da, db = x["id"], y["id"]; break
        else:
            continue
        break
    c1, c2 = st.columns(2)
    ida = c1.selectbox("Recording A", ids, index=ids.index(da), format_func=labels.get)
    idb = c2.selectbox("Recording B", ids, index=ids.index(db), format_func=labels.get)
    if ida == idb:
        st.info("Select two different recordings.")
        return
    byid = {r["id"]: r for r in records}
    try:
        res = analyse_pair(byid[ida], byid[idb], records, models, build_reference())
    except Exception:  # noqa: BLE001
        st.error("The comparison failed.")
        st.code(traceback.format_exc())
        return
    st.session_state["pair_res"] = res
    a, b = res["a"], res["b"]
    pa, pb = st.columns(2)
    for col, r, tag in ((pa, a, "A"), (pb, b, "B")):
        with col:
            d = "date not provided" if pd.isna(r["date"]) else pd.Timestamp(r["date"]).strftime("%A %d %B %Y")
            card(f"<h4>Recording {tag}</h4><div class='meta'>{html.escape(r['name'])}<br>Site <b>{html.escape(r['site'])}</b> · {d}"
                 f"{' · ' + r['time'] if r['time'] else ''}<br>{r['analysed_s']:.1f} s analysed · {len(r['emb'])} segments · native {r['native_sr']} Hz</div>")
            st.audio(r["audio"], sample_rate=SR)
    if not res["same_site"]:
        st.warning("These recordings come from different sites, so differences mix location and time effects.")
    verdict_strip(res)
    interp_card(res)
    figs = figs_for_pair(res)
    t1, t2, t3, t4 = st.tabs(["Spectrograms", "Spectrum & energy", "Acoustic features", "Model outputs"])
    with t1:
        c = st.columns(3)
        for col, k in zip(c, ["A", "B", "D"]):
            with col:
                show(figs[k])
        s = res["spec"]
        note = (f"Both spectrograms use one dB reference (loudest point of either recording = 0 dB) and the same 0-8 kHz scale. The difference is "
                f"<b>B minus A</b> in dB; amber means B has more energy, blue means less. ")
        if abs(s["dur_a"] - s["dur_b"]) > 0.5:
            note += (f"The recordings differ in length ({s['dur_a']:.1f} s vs {s['dur_b']:.1f} s), so the difference covers only the first "
                     f"{s['overlap_s']:.1f} s of each. ")
        note += "Time is measured from the start of each file; it does not imply the sounds occurred at the same clock time."
        st.markdown(f"<p class='muted'>{note}</p>", unsafe_allow_html=True)
    with t2:
        c = st.columns(2)
        with c[0]:
            show(figs["profile"])
        with c[1]:
            show(figs["bands"])
        show(figs["env"])
        st.dataframe(res["spec"]["bands"].style.format({c_: "{:.1f}" for c_ in res["spec"]["bands"].columns[1:]}), hide_index=True, width="stretch")
        st.markdown("<p class='muted'>The profile averages power over time, so recordings of different lengths are directly comparable. Band levels are in dB relative to a fixed arbitrary reference, so only the B - A difference is meaningful.</p>", unsafe_allow_html=True)
    with t3:
        c = st.columns([3, 2])
        with c[0]:
            ftab = res["features"].copy()
            ftab["What it measures"] = ftab["Acoustic feature"].map(lambda f: FEATURE_INFO.get(f, ("",))[0])
            st.dataframe(ftab.style.format({"Recording A": "{:.4f}", "Recording B": "{:.4f}", "Change": "{:+.4f}", "Change (%)": "{:+.1f}%"}, na_rep="-"),
                         hide_index=True, width="stretch")
        with c[1]:
            show(figs["features"])
    with t4:
        c = st.columns(3)
        c[0].metric("Cosine distance (A vs B)", f"{res['rec_cosine']:.4f}")
        c[1].metric("Percentile vs reference pairs", f"{res['rec_percentile']:.0f}%", help=f"Reference group: single reference recordings from one site, {res['bucket']}.")
        c[2].metric("Distance to nearest reference recording", f"{res['nn_dist'][0]:.3f} / {res['nn_dist'][1]:.3f}", help="Recording A / B; compare with other-site distances in the reference data.")
        th = res["thesis"]
        if th is None:
            st.info(f"Model scores not computed. {res['thesis_reason']}")
        else:
            st.markdown("#### Change detection (daily change rate)")
            c = st.columns(4)
            c[0].metric("Daily change rate", f"{th['daily_change_rate']:.4f}")
            c[1].metric("Threshold (95th pct.)", f"{th['change_threshold']:.4f}")
            c[2].metric("Anomaly score", f"{th['change_score']:+.3f}")
            c[3].metric("Classification", "High change" if th["high_change"] else ("Anomaly" if th["change_label"] == -1 else "Typical"))
            st.markdown("#### Habitat generalization (absolute embedding difference)")
            c = st.columns(4)
            c[0].metric("Difference magnitude (L2)", f"{th['diff_l2']:.3f}"); c[1].metric("Decision score", f"{th['gen_score']:.3f}")
            c[2].metric("Threshold", f"{th['gen_threshold']:.3f}"); c[3].metric("Prediction", "Unusual" if th["gen_unusual"] else "Not unusual")
            st.markdown(f"<p class='muted'>Computed from site-date embeddings ({th['n_a']} and {th['n_b']} uploaded recording(s) on the two dates). "
                        f"{'Adequate sampling.' if th['thesis_comparable'] else 'Fewer than ' + str(MIN_RECORDINGS_PER_DATE) + ' recordings on at least one date: scores are indicative only.'}</p>", unsafe_allow_html=True)
    render_downloads(res, "cmp")


def render_downloads(res: dict, key: str) -> None:
    st.markdown("### Download report")
    c = st.columns(3)
    c[0].download_button("Report (HTML, printable to PDF)", build_report_html(res).encode("utf-8"), "ecosound_report.html", "text/html", key=f"h_{key}")
    c[1].download_button("Results (JSON)", json.dumps(build_report_json(res), default=str, indent=2).encode(), "ecosound_report.json", "application/json", key=f"j_{key}")
    c[2].download_button("Feature differences (CSV)", res["features"].to_csv(index=False).encode(), "feature_differences.csv", "text/csv", key=f"c_{key}")



def _pretty(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    for c in ("From", "To"):
        if c in out:
            out[c] = pd.to_datetime(out[c]).dt.strftime("%d %b %Y")
    for c in ("High change", "Gen. unusual", "Adequate sampling"):
        if c in out:
            out[c] = np.where(out[c].astype(bool), "Yes", "No")
    return out.rename(columns={"Gen. score": "Novelty score", "Gen. threshold": "Novelty threshold", "Gen. unusual": "Unusual",
                               "IsolationForest label": "Model label", "Recordings (from/to)": "Recordings"})


def verdict_strip(res: dict) -> None:
    p = res["rec_percentile"]
    lvl, cls = (("Small difference", "ok") if p < 50 else ("Moderate difference", "ok") if p < 90 else
                ("Noticeable difference", "warn") if p < 97.5 else ("Pronounced difference", "alert"))
    chips = [f"<span class='chip {cls}'><b>{lvl}</b> · exceeds {p:.0f}% of reference pairs</span>"]
    th = res["thesis"]
    if th is None:
        chips.append("<span class='chip'>Site-date models not applicable to this pair</span>")
    else:
        chips.append(f"<span class='chip {'alert' if th['high_change'] else 'ok'}'><b>Change rate</b> · {'above' if th['high_change'] else 'below'} threshold</span>")
        chips.append(f"<span class='chip {'alert' if th['gen_unusual'] else 'ok'}'><b>Habitat shift</b> · {'unusual' if th['gen_unusual'] else 'within normal range'}</span>")
        chips.append(f"<span class='chip {'ok' if th['thesis_comparable'] else 'warn'}'><b>Sampling</b> · "
                     f"{'adequate' if th['thesis_comparable'] else 'indicative only (' + str(th['n_a']) + ' and ' + str(th['n_b']) + ' recordings)'}</span>")
    st.markdown("<div class='chips'>" + "".join(chips) + "</div>", unsafe_allow_html=True)


def _single_point_axis(fig: "go.Figure", d: pd.DataFrame) -> None:
    if len(d) == 1:
        t0 = pd.Timestamp(d["To"].iloc[0])
        fig.update_xaxes(range=[t0 - pd.Timedelta(days=3), t0 + pd.Timedelta(days=3)], dtick=86400000, tickformat="%d %b %Y")
    else:
        fig.update_xaxes(tickformat="%d %b %Y")


def _series(records: list[dict], models: dict) -> pd.DataFrame:
    rows = []
    units = site_date_units(records)
    for sid in sorted({u["site"] for u in units}):
        us = [u for u in units if u["site"] == sid]
        for p, c in zip(us[:-1], us[1:]):
            gap = (c["date"] - p["date"]).days
            o = model_outputs(models, p["emb"], c["emb"], gap)
            rows.append({"Site": sid, "From": p["date"], "To": c["date"], "Gap (days)": gap, "Recordings (from/to)": f"{p['n']}/{c['n']}",
                         "Cosine distance": o["cosine_distance"], "Daily change rate": o["daily_change_rate"],
                         "Threshold": o.get("change_threshold"), "Anomaly score": o.get("change_score"),
                         "IsolationForest label": "Anomaly" if o.get("change_label") == -1 else "Normal",
                         "High change": o.get("high_change"), "Gen. score": o.get("gen_score"), "Gen. threshold": o.get("gen_threshold"),
                         "Gen. unusual": o.get("gen_unusual"), "Adequate sampling": min(p["n"], c["n"]) >= MIN_RECORDINGS_PER_DATE})
    return pd.DataFrame(rows)


def page_change(models: dict) -> None:
    st.subheader("Change detection")
    records = st.session_state.get("records", [])
    if models["change"] is None:
        st.error("The change-detection model is unavailable."); return
    cm = models["change"]
    card("<h4>Change detection</h4><p>Measures how far the acoustic character of a site moves between consecutive observation dates, per day, and flags "
         "movements that are unusually large compared with the reference monitoring data.</p>")
    with st.expander("Method details"):
        st.markdown(f"- **Feature:** daily change rate = cosine distance between consecutive site-date BEATs embeddings ÷ days between them\n"
                    f"- **Model:** StandardScaler + IsolationForest (200 trees)\n"
                    f"- **High-change threshold:** {float(cm['threshold']):.4f} (95th percentile of the reference data)")
    df = _series(records, models) if len(records) >= 2 else pd.DataFrame()
    if df.empty:
        st.info("Upload recordings from one site on at least two different dates (Upload & compare) to see the change trend.")
        return
    site = st.selectbox("Site", sorted(df["Site"].unique()))
    d = df[df["Site"] == site]
    fig = go.Figure()
    fig.add_scatter(x=d["To"], y=d["Daily change rate"], mode="lines", line=dict(color=AXIS, width=1.5), showlegend=False, hoverinfo="skip")
    cls = np.where(d["High change"], "High change", np.where(d["IsolationForest label"] == "Anomaly", "Anomaly (below threshold)", "Typical"))
    for name, colr in [("Typical", GREEN), ("Anomaly (below threshold)", AMBER), ("High change", RED)]:
        m = cls == name
        fig.add_scatter(x=d["To"][m], y=d["Daily change rate"][m], mode="markers", name=name, marker=dict(color=colr, size=10),
                        hovertemplate="%{x|%Y-%m-%d}<br>rate %{y:.4f}<extra></extra>")
    fig.add_hline(y=float(cm["threshold"]), line=dict(color=MUTED, dash="dash", width=1), annotation_text="High-change threshold",
                  annotation_font=dict(size=10, color=MUTED))
    fig.update_xaxes(title="Date of later observation"); fig.update_yaxes(title="Daily change rate")
    _single_point_axis(fig, d)
    show(style(fig, 360, f"Acoustic change over time - {site}"))
    if not d["Adequate sampling"].all():
        st.warning(f"Some dates have fewer than {MIN_RECORDINGS_PER_DATE} recordings; sparse sampling inflates change scores in the reference data.")
    cols = ["Site", "From", "To", "Gap (days)", "Recordings (from/to)", "Cosine distance", "Daily change rate", "Threshold", "Anomaly score",
            "IsolationForest label", "High change", "Adequate sampling"]
    st.dataframe(_pretty(d[cols]).style.format({"Cosine distance": "{:.4f}", "Daily change rate": "{:.4f}", "Threshold": "{:.4f}", "Anomaly score": "{:+.3f}"}),
                 hide_index=True, width="stretch")


def page_generalization(models: dict) -> None:
    st.subheader("Habitat generalization")
    gm = models["gen"]
    if gm is None:
        st.error("The generalization model is unavailable."); return
    card("<h4>Habitat generalization</h4><p>Scores how unusual the change between two dates is compared with the patterns learned from the monitoring sites. "
         "It was validated on sites it never saw during fitting. Lower scores are more unusual. This is a <b>novelty signal under distribution shift</b>, not a habitat classifier.</p>")
    with st.expander("Method details"):
        st.markdown(f"- **Input:** 768-dimensional absolute difference between consecutive site-date BEATs embeddings\n"
                    f"- **Model:** IsolationForest (300 trees), fitted on {len(gm['training_sites'])} sites and evaluated on {len(gm['testing_sites'])} held-out sites\n"
                    f"- **Threshold:** {float(gm['threshold']):.4f} (5th percentile of training scores); scores below it are marked unusual")
    records = st.session_state.get("records", [])
    df = _series(records, models) if len(records) >= 2 else pd.DataFrame()
    if df.empty:
        st.info("Upload recordings from one site on at least two different dates (Upload & compare) to score them.")
    else:
        site = st.selectbox("Site", sorted(df["Site"].unique()), key="gsite")
        d = df[df["Site"] == site]
        fig = go.Figure()
        if len(d) == 1:
            fig.add_scatter(x=d["To"], y=d["Gen. score"], mode="markers", marker=dict(color=[RED if u else GREEN for u in d["Gen. unusual"]], size=16),
                            hovertemplate="%{x|%Y-%m-%d}<br>score %{y:.3f}<extra></extra>", showlegend=False)
        else:
            fig.add_bar(x=d["To"], y=d["Gen. score"], marker_color=[RED if u else GREEN for u in d["Gen. unusual"]],
                        hovertemplate="%{x|%Y-%m-%d}<br>score %{y:.3f}<extra></extra>", showlegend=False)
        fig.add_hline(y=float(gm["threshold"]), line=dict(color=MUTED, dash="dash", width=1), annotation_text="Threshold", annotation_font=dict(size=10, color=MUTED))
        fig.update_yaxes(title="Decision score (lower = more unusual)", range=[min(d["Gen. score"].min(), float(gm["threshold"])) - 0.05, max(d["Gen. score"].max(), -0.3) + 0.02])
        _single_point_axis(fig, d)
        fig.update_xaxes(title="Date of later observation")
        show(style(fig, 340, f"Generalization score - {site}"))
        st.dataframe(_pretty(d[["Site", "From", "To", "Recordings (from/to)", "Gen. score", "Gen. threshold", "Gen. unusual", "Adequate sampling"]])
                     .style.format({"Novelty score": "{:.3f}", "Novelty threshold": "{:.3f}"}), hide_index=True, width="stretch")
    st.markdown("<p class='muted'>Validation on held-out sites: 7.4% of observations at unseen sites were flagged versus 5.1% at training sites. Observations with few recordings were flagged much more often (44% for 3 or fewer vs 2% for more than 6 recordings), so score reliability depends on sampling effort.</p>", unsafe_allow_html=True)


def page_history(models: dict, hist: dict) -> None:
    st.subheader("Historical analysis")
    ch = historical_changes()
    site = hist["site"]
    if ch.empty:
        st.info("No historical data."); return
    cm = models["change"]
    thr = float(cm["threshold"]) if cm else None
    tabs = st.tabs(["Site trend", "Coverage", "Anomaly distribution", "Variability"])
    with tabs[0]:
        sid = st.selectbox("Monitoring site", sorted(ch.site_id.unique()))
        d = ch[ch.site_id == sid].sort_values("current_date")
        fig = go.Figure()
        fig.add_scatter(x=d["current_date"], y=d["daily_change_rate"], mode="lines+markers", line=dict(color=GREEN, width=2),
                        marker=dict(size=6, color=np.where(d["anomaly_label"] == -1, AMBER, GREEN)),
                        hovertemplate="%{x|%Y-%m-%d}<br>rate %{y:.4f}<extra></extra>", name="Daily change rate")
        hi = d[d["high_change_flag"] == 1]
        fig.add_scatter(x=hi["current_date"], y=hi["daily_change_rate"], mode="markers", marker=dict(size=11, color=RED), name="High change")
        if thr:
            fig.add_hline(y=thr, line=dict(color=MUTED, dash="dash", width=1), annotation_text="Threshold", annotation_font=dict(size=10, color=MUTED))
        fig.update_xaxes(title="Date"); fig.update_yaxes(title="Daily change rate")
        show(style(fig, 360, f"Acoustic change over time - {sid}"))
        st.markdown("<p class='muted'>Amber points: IsolationForest anomalies. Red points: above the high-change threshold.</p>", unsafe_allow_html=True)
        piv = ch.pivot_table(index="site_id", columns="current_date", values="daily_change_rate")
        hm = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index.astype(str), colorscale=SEQ, zmax=0.03, zmin=0, colorbar=dict(title="Rate", thickness=10),
                                  hovertemplate="%{y}, %{x|%Y-%m-%d}<br>rate %{z:.4f}<extra></extra>"))
        hm.update_yaxes(type="category", title="Site"); hm.update_xaxes(title="Date")
        show(style(hm, 560, "Daily change rate by site and date"))
    with tabs[1]:
        c = st.columns(2)
        daily = site.groupby("recording_date").site_id.nunique().reset_index(name="Active sites")
        f1 = go.Figure(go.Scatter(x=daily["recording_date"], y=daily["Active sites"], fill="tozeroy", line=dict(color=GREEN, width=2), fillcolor="rgba(95,191,138,0.2)"))
        f1.update_xaxes(title="Date"); f1.update_yaxes(title="Active sites")
        with c[0]:
            show(style(f1, 330, "Sites recording per day"))
        f2 = go.Figure(go.Histogram(x=site["num_recordings"], nbinsx=18, marker_color=GREEN))
        f2.update_xaxes(title="Recordings per site-date"); f2.update_yaxes(title="Site-dates")
        with c[1]:
            show(style(f2, 330, "Recordings per site-date"))
        piv = site.pivot_table(index="site_id", columns="recording_date", values="num_recordings", aggfunc="sum")
        hm = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index.astype(str), colorscale=SEQ, colorbar=dict(title="Recordings", thickness=10),
                                  hovertemplate="%{y}, %{x|%Y-%m-%d}<br>%{z} recordings<extra></extra>"))
        hm.update_yaxes(type="category", title="Site"); hm.update_xaxes(title="Date")
        show(style(hm, 560, "Recording coverage (site by date)"))
    with tabs[2]:
        c = st.columns(2)
        bs = ch.groupby("site_id").agg(n=("anomaly_label", "size"), a=("anomaly_label", lambda s: (s == -1).sum())).assign(rate=lambda x: x.a / x.n * 100).sort_values("rate", ascending=False)
        f1 = go.Figure(go.Bar(x=bs.index.astype(str), y=bs["rate"], marker_color=GREEN))
        f1.update_xaxes(title="Site", type="category"); f1.update_yaxes(title="Anomalous transitions (%)")
        with c[0]:
            show(style(f1, 340, "Anomaly rate by site"))
        bd = ch.groupby("current_date").agg(n=("anomaly_label", "size"), a=("anomaly_label", lambda s: (s == -1).sum()))
        bd = bd[bd.n >= 30]
        f2 = go.Figure(go.Scatter(x=bd.index, y=bd.a / bd.n * 100, mode="lines+markers", line=dict(color=AMBER, width=2)))
        f2.update_xaxes(title="Date"); f2.update_yaxes(title="Anomalous transitions (%)")
        with c[1]:
            show(style(f2, 340, "Anomaly rate by date (dates with 30+ transitions)"))
        f3 = go.Figure(go.Histogram(x=ch["daily_change_rate"], nbinsx=60, marker_color=GREEN))
        if thr:
            f3.add_vline(x=thr, line=dict(color=MUTED, dash="dash"), annotation_text="Threshold", annotation_font=dict(size=10, color=MUTED))
        f3.update_xaxes(title="Daily change rate"); f3.update_yaxes(title="Observations")
        show(style(f3, 300, "Distribution of daily change rate"))
    with tabs[3]:
        sid = st.selectbox("Monitoring site", sorted(site.site_id.unique()), key="vsite")
        s = site[site.site_id == sid].sort_values("recording_date")
        v = np.linalg.norm(hist["std"][s["emb_idx"].values], axis=1)       # index through emb_idx: stays aligned
        f = go.Figure()
        f.add_scatter(x=s["recording_date"], y=v, mode="lines+markers", line=dict(color=GREEN, width=2), name="Embedding variability",
                      hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}<extra></extra>")
        f.update_xaxes(title="Date"); f.update_yaxes(title="Within-day embedding spread (L2 norm of std)")
        show(style(f, 340, f"Within-site-date embedding variability - {sid}"))
        bar = go.Figure(go.Bar(x=s["recording_date"], y=s["num_recordings"], marker_color=GREEN))
        bar.update_xaxes(title="Date"); bar.update_yaxes(title="Recordings")
        show(style(bar, 260, "Recordings per date"))


def page_assets(models: dict, hist: dict, dev: bool = False) -> None:
    st.subheader("Reports & validation")
    res = st.session_state.get("pair_res")
    if res is not None:
        st.markdown("The most recent comparison is ready to download.")
        render_downloads(res, "assets")
    else:
        st.info("Run a comparison on the Upload & compare page to generate a report.")
    st.markdown("### Pipeline validation")
    st.markdown("<p class='muted'>Re-embeds original reference soundscapes with this application's pipeline and compares the result with the stored reference embeddings.</p>", unsafe_allow_html=True)
    folder = st.text_input("Reference soundscape folder", str(THESIS_AUDIO)) if dev else str(THESIS_AUDIO)
    if st.button("Run check on 3 recordings"):
        meta, rec = hist["recmeta"], hist["rec"]
        out = []
        for idx in (0, len(meta) // 2, len(meta) - 1):
            rid = meta.recording_id.iloc[idx]
            p = Path(folder) / f"{rid}.ogg"
            if not p.exists():
                st.error(f"Not found: {p}"); break
            base = process_file(models["beats"], p.read_bytes(), 600)
            out.append({"Recording": rid, "Cosine distance to stored": cosine_dist(base["emb"].mean(axis=0), rec[idx]),
                        "Max abs difference": float(np.abs(base["emb"].mean(axis=0) - rec[idx]).max())})
        if out:
            df = pd.DataFrame(out)
            st.dataframe(df, hide_index=True, width="stretch")
            (st.success if df["Cosine distance to stored"].max() < 1e-5 else st.error)(
                "Pipeline reproduces the stored reference embeddings." if df["Cosine distance to stored"].max() < 1e-5 else "Pipeline does NOT match the stored reference embeddings.")
    if dev:
        st.markdown("### Assets")
        paths = [("BEATs checkpoint", BEATS_PATH), ("Change model", CHANGE_PATH), ("Generalization model", GEN_PATH),
                 ("Recording embeddings", T / "recording_embeddings.npy"), ("Recording metadata", T / "recording_metadata.csv"),
                 ("Site-date mean embeddings", T / "site_date_mean_embeddings.npy"), ("Site-date std embeddings", T / "site_date_std_embeddings.npy"),
                 ("Site-date metadata", T / "site_date_metadata.csv")]
        st.dataframe(pd.DataFrame([{"Asset": n, "Available": p.exists(), "Size (MB)": round(p.stat().st_size / 1048576, 2) if p.exists() else None, "Path": str(p)} for n, p in paths]),
                     hide_index=True, width="stretch")


# --------------------------------------------------------------------------- main
def main() -> None:
    st.set_page_config(page_title="EcoSound AI", page_icon="🌿", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    models = load_models()
    hist = load_history()
    st.sidebar.markdown("## 🌿 EcoSound AI")
    st.sidebar.caption("Self-supervised soundscape change monitoring")
    page = st.sidebar.radio("Workspace", ["Overview", "Upload & compare", "Change detection", "Habitat generalization", "Historical analysis", "Reports & validation"],
                            label_visibility="collapsed")
    st.sidebar.divider()
    dev = st.sidebar.toggle("Developer diagnostics", value=False, help="Show full tracebacks, file paths and asset details.")
    st.sidebar.caption("Research prototype · BirdCLEF 2025 · BEATs")
    if models["errors"]:
        with st.sidebar.expander("Model loading diagnostics", expanded=True):
            for err in models["errors"]:
                st.error(err)
    st.markdown("# EcoSound AI")
    st.markdown("<p class='muted'>Compare environmental recordings, hear and see how they differ, and read an evidence-based explanation of what changed.</p>", unsafe_allow_html=True)
    try:
        if page == "Overview":
            page_overview(models, hist)
        elif page == "Upload & compare":
            page_upload(models, hist, dev)
        elif page == "Change detection":
            page_change(models)
        elif page == "Habitat generalization":
            page_generalization(models)
        elif page == "Historical analysis":
            page_history(models, hist)
        else:
            page_assets(models, hist, dev)
    except Exception as exc:  # noqa: BLE001
        st.error(f"{type(exc).__name__}: {exc}")
        if dev:
            st.code(traceback.format_exc())
    st.divider()
    st.caption("EcoSound AI detects acoustic change. It does not identify species, and anomaly flags are screening signals, not confirmed ecological change.")


if __name__ == "__main__":
    main()
