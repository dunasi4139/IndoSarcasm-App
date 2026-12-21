import html
import json
import os

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel, AutoTokenizer


# ============================================================
# IndoSarcasm Detector | Final Project Research Prototype
# Arsitektur model mengikuti Notebook 03 secara identik.
# ============================================================

MODEL_REPO = "Dunasi4139/indo-sarcasm-indobert"
CHECKPOINT_FILE = "best_model_fp16.pt"
METADATA_FILE = "metadata.json"

LABELS = {0: "Non-Sarkasme", 1: "Sarkasme"}
LABEL_STYLE = {
    0: {
        "color": "#047857",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
        "badge": "Tidak Terindikasi Sarkasme",
        "icon": "✓",
    },
    1: {
        "color": "#B91C1C",
        "bg": "#FEF2F2",
        "border": "#FECACA",
        "badge": "Terindikasi Sarkasme",
        "icon": "!",
    },
}

METHOD_LABELS = {
    "ce": "Cross-Entropy (CE)",
    "scl": "Supervised Contrastive Learning (SCL)",
    "focal": "Focal Loss",
    "scl_focal": "SCL + Focal Loss",
}

EXAMPLE_TEXTS = [
    "Pilih contoh kalimat...",
    "Wah, cepat sekali pelayanannya, saya cuma menunggu dua jam.",
    "Terima kasih atas bantuannya, pekerjaan saya jadi lebih mudah.",
    "Hebat sekali, tugasnya baru diberikan lima menit sebelum dikumpulkan.",
    "Luar biasa, macet dua jam bikin perjalanan pulang terasa seperti liburan.",
    "Presentasi hari ini jelas dan sangat membantu memahami materi.",
]

st.set_page_config(
    page_title="IndoSarcasm | Deteksi Sarkasme Bahasa Indonesia",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling -----------------------------
# Warna teks dan latar belakang dikunci eksplisit agar tetap tajam
# baik pada browser/Streamlit mode terang maupun mode gelap.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --bg-page: #F4F7FA;
  --surface: #FFFFFF;
  --surface-soft: #F8FAFC;
  --ink: #0F172A;
  --ink-secondary: #334155;
  --muted: #64748B;
  --border: #E2E8F0;
  --border-strong: #CBD5E1;
  --accent: #0F766E;
  --accent-dark: #0D5C56;
  --accent-soft: #CCFBF1;
  --navy: #0B1F2E;
  --navy-2: #12344D;
  --danger: #DC2626;
}

html, body, .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
  color: var(--ink) !important;
}

.stApp {
  background: linear-gradient(180deg, #EEF3F7 0%, #F7FAFC 35%, #FFFFFF 100%) !important;
}

/* Header Streamlit atas dibuat bersih agar hero tidak terpotong */
header[data-testid="stHeader"] {
  background: rgba(238, 243, 247, 0.92) !important;
  backdrop-filter: blur(8px);
  border-bottom: 1px solid #E2E8F0;
}
header[data-testid="stHeader"] * {
  color: #1E293B !important;
}

.block-container {
  max-width: 1120px !important;
  padding-top: 4.1rem !important;
  padding-bottom: 3rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
}

/* ----------------------------- Sidebar ----------------------------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #091B29 0%, #0D2638 100%) !important;
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.5rem;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
  color: #E2E8F0;
}
[data-testid="stSidebar"] hr {
  border-color: rgba(148, 163, 184, 0.2) !important;
  margin: 1rem 0 !important;
}

.sb-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  margin-bottom: 0.35rem;
}
.sb-logo {
  width: 42px;
  height: 42px;
  border-radius: 12px;
  background: linear-gradient(135deg, #14B8A6 0%, #0F766E 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.25rem;
  box-shadow: 0 6px 18px rgba(20, 184, 166, 0.3);
  flex-shrink: 0;
}
.sb-title {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.28rem;
  font-weight: 800;
  color: #FFFFFF !important;
  line-height: 1.15;
}
.sb-sub {
  font-size: 0.68rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #94A3B8 !important;
  font-weight: 700;
  margin-top: 0.15rem;
}
.sb-label {
  font-size: 0.7rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #7DD3FC !important;
  font-weight: 700;
  margin-bottom: 0.45rem;
}
.sb-card {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 14px;
  padding: 0.95rem 1rem;
  margin-bottom: 0.85rem;
}
.sb-card-highlight {
  background: linear-gradient(145deg, rgba(20, 184, 166, 0.18), rgba(15, 118, 110, 0.08));
  border: 1px solid rgba(45, 212, 191, 0.35);
}
.sb-card-title {
  font-size: 0.94rem;
  font-weight: 700;
  color: #FFFFFF !important;
  margin-bottom: 0.2rem;
}
.sb-card-desc {
  font-size: 0.8rem;
  color: #CBD5E1 !important;
  line-height: 1.45;
}
.sb-metric-label {
  font-size: 0.72rem;
  color: #99F6E4 !important;
  font-weight: 600;
  letter-spacing: 0.03em;
}
.sb-metric-value {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 2rem;
  font-weight: 800;
  color: #FFFFFF !important;
  line-height: 1.15;
  margin: 0.2rem 0 0.5rem 0;
  font-variant-numeric: tabular-nums;
}
.sb-kv {
  display: flex;
  justify-content: space-between;
  font-size: 0.78rem;
  padding: 0.26rem 0;
  border-top: 1px solid rgba(255, 255, 255, 0.08);
  color: #CBD5E1 !important;
}
.sb-kv strong {
  color: #FFFFFF !important;
  font-weight: 700;
}
.sb-note {
  font-size: 0.74rem;
  color: #94A3B8 !important;
  line-height: 1.45;
}

/* ----------------------------- Hero ----------------------------- */
.hero {
  position: relative;
  overflow: hidden;
  background: linear-gradient(125deg, #0B1F2E 0%, #103A52 52%, #0F766E 100%);
  padding: 2rem 2.2rem;
  border-radius: 20px;
  color: #FFFFFF;
  margin-bottom: 1.4rem;
  box-shadow: 0 16px 38px rgba(11, 31, 46, 0.14);
}
.hero::after {
  content: "";
  position: absolute;
  right: -60px;
  top: -70px;
  width: 260px;
  height: 260px;
  border-radius: 999px;
  background: radial-gradient(circle, rgba(94, 234, 212, 0.25) 0%, rgba(94, 234, 212, 0) 70%);
  pointer-events: none;
}
.hero-kicker {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  font-weight: 700;
  color: #99F6E4;
  margin-bottom: 0.65rem;
}
.hero-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: #2DD4BF;
  display: inline-block;
}
.hero h1 {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: 2.1rem !important;
  line-height: 1.15 !important;
  margin: 0 0 0.55rem 0 !important;
  color: #FFFFFF !important;
  font-weight: 800 !important;
  letter-spacing: -0.02em;
}
.hero p {
  margin: 0;
  max-width: 700px;
  color: #E2F1F2 !important;
  font-size: 0.96rem;
  line-height: 1.6;
}
.pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-top: 1.15rem;
}
.pill {
  display: inline-flex;
  align-items: center;
  padding: 0.34rem 0.78rem;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.1);
  border: 1px solid rgba(255, 255, 255, 0.22);
  color: #F0FDFA !important;
  font-size: 0.76rem;
  font-weight: 600;
}

/* ----------------------------- Tabs ----------------------------- */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.5rem;
  border-bottom: 2px solid #E2E8F0 !important;
  padding-bottom: 0;
  margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab-border"] {
  background-color: #E2E8F0 !important;
}
.stTabs button[data-baseweb="tab"],
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  color: #334155 !important;
  border-radius: 10px 10px 0 0;
  padding: 0.65rem 1.05rem !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  border: none !important;
  opacity: 1 !important;
}
.stTabs button[data-baseweb="tab"] *,
.stTabs [data-baseweb="tab"] *,
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] div,
.stTabs [data-baseweb="tab"] span {
  color: #334155 !important;
  opacity: 1 !important;
  font-weight: 600 !important;
}
.stTabs button[data-baseweb="tab"]:hover *,
.stTabs [data-baseweb="tab"]:hover p {
  color: #0F172A !important;
}
.stTabs button[aria-selected="true"] *,
.stTabs [aria-selected="true"] p,
.stTabs [aria-selected="true"] div,
.stTabs [aria-selected="true"] span {
  color: #0F766E !important;
  font-weight: 800 !important;
  opacity: 1 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
  background-color: #0F766E !important;
  height: 3px !important;
  border-radius: 3px 3px 0 0;
}

/* -------------------- Force High-Contrast Form Inputs -------------------- */
.stSelectbox label,
.stTextArea label,
.stFileUploader label {
  color: #0F172A !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
  margin-bottom: 0.3rem !important;
}
.stSelectbox label p,
.stTextArea label p,
.stFileUploader label p {
  color: #0F172A !important;
  font-weight: 600 !important;
}

/* Selectbox */
div[data-baseweb="select"] > div {
  background-color: #FFFFFF !important;
  color: #0F172A !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 12px !important;
  min-height: 2.8rem !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
div[data-baseweb="select"] * {
  color: #0F172A !important;
}
div[data-baseweb="select"] > div:focus-within {
  border-color: #0F766E !important;
  box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.15) !important;
}
ul[role="listbox"], div[data-baseweb="popover"] > div {
  background-color: #FFFFFF !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 12px !important;
}
ul[role="listbox"] li {
  color: #0F172A !important;
  background-color: #FFFFFF !important;
}
ul[role="listbox"] li:hover,
ul[role="listbox"] li[aria-selected="true"] {
  background-color: #F0FDFA !important;
  color: #0F766E !important;
}

/* TextArea */
.stTextArea textarea {
  background-color: #FFFFFF !important;
  color: #0F172A !important;
  caret-color: #0F766E !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 14px !important;
  padding: 0.9rem 1rem !important;
  font-size: 0.96rem !important;
  line-height: 1.55 !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.stTextArea textarea::placeholder {
  color: #94A3B8 !important;
}
.stTextArea textarea:focus {
  border-color: #0F766E !important;
  box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.15) !important;
}
div[data-baseweb="textarea"] {
  background-color: #FFFFFF !important;
  border-radius: 14px !important;
}

/* File Uploader */
[data-testid="stFileUploaderDropzone"] {
  background-color: #FFFFFF !important;
  border: 1.5px dashed #94A3B8 !important;
  border-radius: 14px !important;
  color: #334155 !important;
}
[data-testid="stFileUploaderDropzone"] * {
  color: #334155 !important;
}
[data-testid="stFileUploaderDropzone"] button {
  background-color: #F1F5F9 !important;
  color: #0F172A !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 9px !important;
}

/* Primary & Secondary Buttons */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0F766E 0%, #0D5C56 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 12px !important;
  min-height: 2.95rem !important;
  font-weight: 700 !important;
  font-size: 0.94rem !important;
  box-shadow: 0 6px 16px rgba(15, 118, 110, 0.24) !important;
  transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #115E59 0%, #0B4B46 100%) !important;
  box-shadow: 0 8px 20px rgba(15, 118, 110, 0.3) !important;
}
.stButton > button[kind="primary"]:disabled {
  background: #CBD5E1 !important;
  color: #64748B !important;
  box-shadow: none !important;
}
.stButton > button p,
.stDownloadButton > button p {
  color: inherit !important;
  font-weight: 700 !important;
}

/* General text readability inside main panel */
.main-content p, .main-content li, .stMarkdown p, .stMarkdown li {
  color: #334155;
}
.stCaption, [data-testid="stCaptionContainer"] p {
  color: #64748B !important;
}
code {
  background: #F1F5F9 !important;
  color: #0F766E !important;
  padding: 0.12rem 0.38rem !important;
  border-radius: 6px !important;
  font-size: 0.85em !important;
}

/* ----------------------------- Cards ----------------------------- */
.section-header {
  margin-bottom: 1rem;
}
.section-title {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.25rem;
  font-weight: 800;
  color: #0F172A;
  margin: 0 0 0.2rem 0;
  letter-spacing: -0.01em;
}
.section-sub {
  color: #64748B;
  font-size: 0.91rem;
  margin: 0;
}

.result-grid-card {
  border-radius: 16px;
  padding: 1.25rem 1.35rem;
  border: 1px solid var(--border);
  background: #FFFFFF;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
  height: 100%;
}
.result-eyebrow {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: #64748B;
  font-weight: 700;
  margin-bottom: 0.45rem;
}
.result-value {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.85rem;
  font-weight: 800;
  line-height: 1.15;
  margin: 0 0 0.4rem 0;
  color: #0F172A;
  font-variant-numeric: tabular-nums;
}
.result-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.28rem 0.65rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 700;
}
.result-note {
  color: #64748B;
  font-size: 0.82rem;
  margin-top: 0.45rem;
}

.prob-panel {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.2rem 1.35rem;
  margin-top: 0.9rem;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}
.prob-title {
  font-size: 0.86rem;
  font-weight: 700;
  color: #0F172A;
  margin-bottom: 0.85rem;
}
.prob-row {
  margin-bottom: 0.75rem;
}
.prob-row:last-child {
  margin-bottom: 0;
}
.prob-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.84rem;
  font-weight: 600;
  color: #334155;
  margin-bottom: 0.32rem;
}
.prob-track {
  width: 100%;
  height: 11px;
  background: #F1F5F9;
  border-radius: 999px;
  overflow: hidden;
}
.prob-fill {
  height: 100%;
  border-radius: 999px;
}

.stat-card {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.15rem;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
}
.stat-label {
  font-size: 0.75rem;
  font-weight: 600;
  color: #64748B;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.stat-value {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.65rem;
  font-weight: 800;
  color: #0F172A;
  margin-top: 0.25rem;
  font-variant-numeric: tabular-nums;
}

.spec-card {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.2rem 1.35rem;
  height: 100%;
}
.spec-card h4 {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 0.96rem;
  font-weight: 800;
  color: #0F172A;
  margin: 0 0 0.75rem 0;
}
.spec-row {
  display: flex;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.45rem 0;
  border-bottom: 1px solid #F1F5F9;
  font-size: 0.85rem;
}
.spec-row:last-child {
  border-bottom: none;
}
.spec-key {
  color: #64748B;
  font-weight: 500;
}
.spec-val {
  color: #0F172A;
  font-weight: 700;
  text-align: right;
}

.hint-box {
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-left: 4px solid #0F766E;
  border-radius: 10px;
  padding: 0.75rem 1rem;
  font-size: 0.83rem;
  color: #334155;
  line-height: 1.5;
  margin-top: 0.35rem;
}

.footer {
  border-top: 1px solid var(--border);
  margin-top: 2.5rem;
  padding-top: 1.15rem;
  color: #64748B;
  font-size: 0.8rem;
  text-align: center;
}
.footer strong {
  color: #334155;
}
</style>
""", unsafe_allow_html=True)


# ----------------------------- Model -----------------------------
class IndoBERTForSarcasm(nn.Module):
    """Arsitektur identik dengan class pada Notebook 03."""
    def __init__(self, model_name, projection_dim=128, dropout=0.1):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_config(config)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)
        self.projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, projection_dim),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        pooled = outputs.last_hidden_state[:, 0]
        dropped = self.dropout(pooled)
        logits = self.classifier(dropped)
        projection = F.normalize(self.projection(pooled), p=2, dim=1)
        return logits, projection


def get_hf_token():
    try:
        return st.secrets.get("HF_TOKEN", None)
    except Exception:
        return os.environ.get("HF_TOKEN")


def confidence_tier(prob: float) -> str:
    if prob >= 0.85:
        return "Keyakinan Tinggi"
    if prob >= 0.65:
        return "Keyakinan Sedang"
    return "Keyakinan Rendah"


@st.cache_resource(show_spinner=False)
def load_model(repo_id: str, token: str | None):
    checkpoint_path = hf_hub_download(
        repo_id=repo_id,
        filename=CHECKPOINT_FILE,
        token=token,
    )
    metadata_path = hf_hub_download(
        repo_id=repo_id,
        filename=METADATA_FILE,
        token=token,
    )

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = meta.get("model_name", "indobenchmark/indobert-base-p1")
    projection_dim = int(meta.get("projection_dim", 128))
    dropout = float(meta.get("dropout", 0.1))
    max_length = int(meta.get("max_length", 128))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = IndoBERTForSarcasm(
        model_name=model_name,
        projection_dim=projection_dim,
        dropout=dropout,
    )

    # Checkpoint milik pemilik aplikasi; weights_only=False diperlukan
    # untuk format serialisasi PyTorch legacy jika ada.
    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)
    model.to(torch.device("cpu"))
    model.eval()
    return tokenizer, model, max_length, meta


def predict(texts, tokenizer, model, max_length, batch_size=8):
    results = []
    clean_texts = ["" if pd.isna(x) else str(x) for x in texts]
    for start in range(0, len(clean_texts), batch_size):
        batch = clean_texts[start:start + batch_size]
        encoded = tokenizer(
            batch,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits, _ = model(**encoded)
            probabilities = torch.softmax(logits.float(), dim=1).cpu()

        for original, probs in zip(batch, probabilities):
            predicted = int(probs.argmax().item())
            results.append({
                "teks": original,
                "prediksi": LABELS[predicted],
                "confidence": float(probs[predicted]),
                "prob_non_sarkasme": float(probs[0]),
                "prob_sarkasme": float(probs[1]),
            })
    return pd.DataFrame(results)


# ----------------------------- Header -----------------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker"><span class="hero-dot"></span>Final Project · Data Science · NLP Bahasa Indonesia</div>
  <h1>IndoSarcasm Detector</h1>
  <p>Sistem deteksi sarkasme berbahasa Indonesia berbasis <strong>IndoBERT</strong> yang telah melalui fine-tuning untuk klasifikasi biner teks media sosial secara cepat dan terukur.</p>
  <div class="pill-row">
    <span class="pill">Backbone: IndoBERT-Base-P1</span>
    <span class="pill">Task: Binary Classification</span>
    <span class="pill">Mode: Single &amp; Batch CSV</span>
    <span class="pill">Runtime: PyTorch CPU</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Load Model -----------------------------
token = get_hf_token()
try:
    with st.spinner("Menyiapkan model IndoBERT dari Hugging Face..."):
        tokenizer, model, max_length, metadata = load_model(MODEL_REPO, token)
except Exception as exc:
    st.error("Model belum berhasil dimuat.")
    st.markdown(
        "Periksa nama file checkpoint dan metadata pada repository Hugging Face, "
        "izin token Read jika repository bersifat private, serta versi Python dan library."
    )
    with st.expander("Detail teknis error"):
        st.exception(exc)
    st.stop()

model_name = metadata.get("model_name", "indobenchmark/indobert-base-p1")
source = str(metadata.get("source_dataset", "twitter"))
source_title = source.capitalize()
method_key = str(metadata.get("method", "ce")).lower()
method_display = METHOD_LABELS.get(method_key, method_key.upper())
seed = metadata.get("seed", "-")
best_epoch = metadata.get("best_epoch", "-")
val_f1 = metadata.get("validation_macro_f1")
val_f1_text = f"{float(val_f1):.4f}" if val_f1 is not None else "—"

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
      <div class="sb-logo">🔎</div>
      <div>
        <div class="sb-title">IndoSarcasm</div>
        <div class="sb-sub">Indonesian Sarcasm Detection</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown('<div class="sb-label">Model Aktif</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sb-card">
      <div class="sb-card-title">IndoBERT + {html.escape(method_display)}</div>
      <div class="sb-card-desc">Fine-tuned pada dataset {html.escape(source_title)} Indonesia untuk klasifikasi sarkasme biner.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-label">Informasi Checkpoint</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sb-card sb-card-highlight">
      <div class="sb-metric-label">Validation Macro-F1</div>
      <div class="sb-metric-value">{html.escape(val_f1_text)}</div>
      <div class="sb-kv"><span>Metode</span><strong>{html.escape(method_key.upper())}</strong></div>
      <div class="sb-kv"><span>Seed</span><strong>{html.escape(str(seed))}</strong></div>
      <div class="sb-kv"><span>Best Epoch</span><strong>{html.escape(str(best_epoch))}</strong></div>
      <div class="sb-kv"><span>Max Length</span><strong>{html.escape(str(max_length))} token</strong></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sb-note">Nilai di atas adalah metrik validasi untuk pemilihan checkpoint, '
        'bukan skor pengujian akhir (test set). Model berjalan pada CPU server.</div>',
        unsafe_allow_html=True,
    )

# ----------------------------- Main Tabs -----------------------------
tab_single, tab_batch, tab_about = st.tabs([
    "Analisis Teks",
    "Analisis CSV",
    "Informasi Model",
])

with tab_single:
    st.markdown("""
    <div class="section-header">
      <div class="section-title">Uji Sebuah Kalimat</div>
      <p class="section-sub">Pilih contoh atau ketik kalimat berbahasa Indonesia untuk mendeteksi indikasi sarkasme beserta distribusi probabilitasnya.</p>
    </div>
    """, unsafe_allow_html=True)

    sample = st.selectbox("Contoh teks (opsional)", EXAMPLE_TEXTS)
    default_text = "" if sample == EXAMPLE_TEXTS[0] else sample
    user_text = st.text_area(
        "Teks yang akan dianalisis",
        value=default_text,
        height=135,
        placeholder="Contoh: Wah, luar biasa sekali, datang tepat waktu setelah acara selesai.",
    )

    col_btn, col_info = st.columns([1.05, 2.2])
    with col_btn:
        analyze = st.button(
            "Analisis sekarang  →",
            type="primary",
            use_container_width=True,
            disabled=not user_text.strip(),
        )
    with col_info:
        char_count = len(user_text.strip())
        word_count = len(user_text.strip().split()) if char_count else 0
        st.markdown(
            f'<div class="hint-box"><strong>Input:</strong> {word_count} kata · {char_count} karakter &nbsp;|&nbsp; '
            'Hasil merupakan prediksi model statistik, bukan penilaian mutlak terhadap maksud penulis.</div>',
            unsafe_allow_html=True,
        )

    if analyze:
        with st.spinner("Menganalisis teks dengan IndoBERT..."):
            result = predict([user_text], tokenizer, model, max_length).iloc[0]
        pred_id = 1 if result["prediksi"] == "Sarkasme" else 0
        style = LABEL_STYLE[pred_id]
        prob_non = float(result["prob_non_sarkasme"])
        prob_sar = float(result["prob_sarkasme"])
        conf = float(result["confidence"])

        st.markdown("<div style='height:1.15rem'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:1.1rem;margin-bottom:0.75rem;">Hasil Analisis</div>', unsafe_allow_html=True)

        left, right = st.columns([1.15, 1])
        with left:
            st.markdown(
                f"""
                <div class="result-grid-card" style="background:{style['bg']};border-color:{style['border']};border-left:5px solid {style['color']};">
                  <div class="result-eyebrow">Klasifikasi Model</div>
                  <div class="result-value" style="color:{style['color']};">{html.escape(result['prediksi'])}</div>
                  <span class="result-badge" style="background:#FFFFFF;color:{style['color']};border:1px solid {style['border']};">
                    {style['icon']} {html.escape(style['badge'])}
                  </span>
                  <div class="result-note">Keputusan berdasarkan probabilitas softmax tertinggi antar dua kelas.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(
                f"""
                <div class="result-grid-card">
                  <div class="result-eyebrow">Confidence Model</div>
                  <div class="result-value">{conf:.1%}</div>
                  <span class="result-badge" style="background:#F0FDFA;color:#0F766E;border:1px solid #99F6E4;">
                    {html.escape(confidence_tier(conf))}
                  </span>
                  <div class="result-note">Probabilitas softmax untuk kelas terpilih (bukan jaminan akurasi).</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="prob-panel">
              <div class="prob-title">Distribusi Probabilitas Kelas</div>
              <div class="prob-row">
                <div class="prob-head">
                  <span>Non-Sarkasme (Kelas 0)</span>
                  <span style="color:#047857;font-variant-numeric:tabular-nums;">{prob_non:.2%}</span>
                </div>
                <div class="prob-track">
                  <div class="prob-fill" style="width:{prob_non * 100:.2f}%;background:linear-gradient(90deg,#10B981,#059669);"></div>
                </div>
              </div>
              <div class="prob-row">
                <div class="prob-head">
                  <span>Sarkasme (Kelas 1)</span>
                  <span style="color:#B91C1C;font-variant-numeric:tabular-nums;">{prob_sar:.2%}</span>
                </div>
                <div class="prob-track">
                  <div class="prob-fill" style="width:{prob_sar * 100:.2f}%;background:linear-gradient(90deg,#F87171,#DC2626);"></div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_batch:
    st.markdown("""
    <div class="section-header">
      <div class="section-title">Analisis Batch (File CSV)</div>
      <p class="section-sub">Unggah file CSV, pilih kolom teks, lalu jalankan klasifikasi sarkasme sekaligus untuk seluruh baris.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Unggah file CSV",
        type=["csv"],
        help="File CSV harus memiliki minimal satu kolom yang berisi teks.",
    )
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            if data.empty:
                st.warning("File CSV tidak memiliki baris data.")
            else:
                st.markdown(f"**Pratinjau data** ({len(data):,} baris · {len(data.columns)} kolom)")
                st.dataframe(data.head(8), use_container_width=True)
                text_column = st.selectbox("Pilih kolom teks yang akan dianalisis", data.columns.tolist())

                if st.button("Proses seluruh data  →", type="primary"):
                    with st.spinner(f"Menganalisis {len(data):,} teks..."):
                        predictions = predict(
                            data[text_column].fillna("").astype(str).tolist(),
                            tokenizer,
                            model,
                            max_length,
                        )
                    output = data.copy()
                    output["prediksi"] = predictions["prediksi"]
                    output["confidence"] = predictions["confidence"].round(4)
                    output["prob_non_sarkasme"] = predictions["prob_non_sarkasme"].round(4)
                    output["prob_sarkasme"] = predictions["prob_sarkasme"].round(4)

                    total = len(output)
                    count_sarcasm = int((output["prediksi"] == "Sarkasme").sum())
                    count_non = total - count_sarcasm
                    avg_conf = float(output["confidence"].mean())
                    pct_sar = (count_sarcasm / total * 100) if total else 0.0
                    pct_non = (count_non / total * 100) if total else 0.0

                    m1, m2, m3, m4 = st.columns(4)
                    m1.markdown(f'<div class="stat-card"><div class="stat-label">Total Teks</div><div class="stat-value">{total:,}</div></div>', unsafe_allow_html=True)
                    m2.markdown(f'<div class="stat-card" style="border-top:3px solid #DC2626;"><div class="stat-label">Sarkasme</div><div class="stat-value" style="color:#B91C1C;">{count_sarcasm:,}</div></div>', unsafe_allow_html=True)
                    m3.markdown(f'<div class="stat-card" style="border-top:3px solid #059669;"><div class="stat-label">Non-Sarkasme</div><div class="stat-value" style="color:#047857;">{count_non:,}</div></div>', unsafe_allow_html=True)
                    m4.markdown(f'<div class="stat-card" style="border-top:3px solid #0F766E;"><div class="stat-label">Rata-rata Conf.</div><div class="stat-value" style="color:#0F766E;">{avg_conf:.1%}</div></div>', unsafe_allow_html=True)

                    st.markdown(
                        f"""
                        <div class="prob-panel" style="margin-bottom:1rem;">
                          <div class="prob-title">Proporsi Hasil Prediksi</div>
                          <div class="prob-head">
                            <span style="color:#047857;">Non-Sarkasme: {pct_non:.1f}%</span>
                            <span style="color:#B91C1C;">Sarkasme: {pct_sar:.1f}%</span>
                          </div>
                          <div class="prob-track" style="display:flex;height:13px;">
                            <div style="width:{pct_non:.2f}%;background:#10B981;"></div>
                            <div style="width:{pct_sar:.2f}%;background:#EF4444;"></div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.dataframe(output, use_container_width=True)
                    st.download_button(
                        "Unduh hasil analisis (.csv)",
                        data=output.to_csv(index=False).encode("utf-8-sig"),
                        file_name="hasil_prediksi_indosarcasm.csv",
                        mime="text/csv",
                        type="primary",
                    )
        except Exception as exc:
            st.error(f"CSV tidak dapat diproses: {exc}")

with tab_about:
    st.markdown("""
    <div class="section-header">
      <div class="section-title">Dokumentasi Model &amp; Eksperimen</div>
      <p class="section-sub">Ringkasan arsitektur, konfigurasi pelatihan, dan batasan interpretasi untuk prototipe penelitian.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="spec-card">
              <h4>Konfigurasi Checkpoint</h4>
              <div class="spec-row"><span class="spec-key">Backbone</span><span class="spec-val">{html.escape(model_name)}</span></div>
              <div class="spec-row"><span class="spec-key">Metode / Loss</span><span class="spec-val">{html.escape(method_display)}</span></div>
              <div class="spec-row"><span class="spec-key">Dataset Sumber</span><span class="spec-val">{html.escape(source_title)} Indonesia</span></div>
              <div class="spec-row"><span class="spec-key">Max Sequence Length</span><span class="spec-val">{html.escape(str(max_length))} token</span></div>
              <div class="spec-row"><span class="spec-key">Random Seed</span><span class="spec-val">{html.escape(str(seed))}</span></div>
              <div class="spec-row"><span class="spec-key">Best Epoch</span><span class="spec-val">{html.escape(str(best_epoch))}</span></div>
              <div class="spec-row"><span class="spec-key">Validation Macro-F1</span><span class="spec-val" style="color:#0F766E;">{html.escape(val_f1_text)}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="spec-card">
              <h4>Skema Label &amp; Interpretasi</h4>
              <div class="spec-row"><span class="spec-key">Kelas 0</span><span class="spec-val" style="color:#047857;">Non-Sarkasme</span></div>
              <div class="spec-row"><span class="spec-key">Kelas 1</span><span class="spec-val" style="color:#B91C1C;">Sarkasme</span></div>
              <div class="spec-row"><span class="spec-key">Skor Confidence</span><span class="spec-val">Probabilitas Softmax</span></div>
              <div class="spec-row"><span class="spec-key">Metrik Utama</span><span class="spec-val">Macro-F1</span></div>
              <div class="spec-row"><span class="spec-key">Arsitektur Head</span><span class="spec-val">Linear Classifier + Projection</span></div>
              <div class="spec-row"><span class="spec-key">Repositori</span><span class="spec-val"><a href="https://huggingface.co/""" + html.escape(MODEL_REPO) + """" target="_blank" style="color:#0F766E;text-decoration:none;">Hugging Face ↗</a></span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="hint-box" style="margin-top:1rem;">
          <strong>Catatan Metodologi:</strong> Nilai Validation Macro-F1 pada panel samping digunakan untuk pemilihan checkpoint terbaik selama pelatihan.
          Evaluasi kinerja akhir dan generalisasi lintas-domain (Twitter ↔ Reddit) harus merujuk pada pengujian pada <em>test set</em> terpisah.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer"><strong>IndoSarcasm Detector</strong> · Indonesian NLP Final Project · Powered by IndoBERT &amp; Streamlit</div>',
    unsafe_allow_html=True,
)
