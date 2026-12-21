from pathlib import Path
import json
import os
import html

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoConfig, AutoModel

# ============================================================
# IndoSarcasm | Redesigned research application
# Model architecture follows the supplied Notebook 03 code.
# ============================================================

MODEL_REPO = "Dunasi4139/indo-sarcasm-indobert"
CHECKPOINT_FILE = "best_model_fp16.pt"
METADATA_FILE = "metadata.json"

LABELS = {0: "Non-Sarkasme", 1: "Sarkasme"}
COLORS = {0: "#147D64", 1: "#C65353"}

st.set_page_config(
    page_title="IndoSarcasm — Indonesian Sarcasm Detector",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Visual system -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --ink:#172B3A; --muted:#647789; --line:#E5EBF0;
  --paper:#F4F7FA; --teal:#126B68; --teal2:#E8F4F2;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#F4F7FA; color:var(--ink); }
[data-testid="stHeader"] { background:rgba(244,247,250,.92); }
.block-container { max-width:1320px; padding:2rem 2.3rem 3rem; }
h1,h2,h3 { font-family:'Manrope','DM Sans',sans-serif !important; color:#172B3A; }
p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color:#34495A; }

/* Sidebar */
[data-testid="stSidebar"] {
  background:#102B3A;
  border-right:1px solid #244454;
}
[data-testid="stSidebar"] * { color:#EDF4F7; }
[data-testid="stSidebar"] [data-testid="stMetric"] {
  background:#183B4B; border:1px solid #315565; border-radius:15px;
}
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color:#B9CCD4 !important; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color:#FFFFFF !important; }
[data-testid="stSidebar"] hr { border-color:#355363; }
[data-testid="stSidebar"] .stCaption { color:#B9CCD4 !important; }

/* Hero */
.hero {
  position:relative; overflow:hidden;
  background:linear-gradient(115deg,#102F43 0%,#135E65 58%,#17877B 100%);
  padding:2.5rem 2.7rem; border-radius:26px; color:#fff;
  box-shadow:0 18px 45px rgba(16,47,67,.16); margin-bottom:1.5rem;
}
.hero:after {
  content:""; position:absolute; width:330px; height:330px; right:-95px; top:-155px;
  border:1px solid rgba(255,255,255,.18); border-radius:50%;
  box-shadow:0 0 0 35px rgba(255,255,255,.035),0 0 0 75px rgba(255,255,255,.025);
}
.hero-kicker { color:#BCE7DE; font-size:.76rem; letter-spacing:.17em; font-weight:800; text-transform:uppercase; }
.hero h1 { color:#fff !important; font-size:clamp(2.2rem,4vw,3.25rem); line-height:1.08; margin:.65rem 0 .8rem; font-weight:800; }
.hero p { color:#E3F0F1 !important; max-width:720px; font-size:1.02rem; line-height:1.7; margin:0; }
.hero-chip { display:inline-block; margin-top:1.25rem; border:1px solid rgba(255,255,255,.28); color:#F4FFFC; border-radius:99px; padding:.42rem .8rem; font-size:.78rem; font-weight:700; }

/* Cards and section labels */
.eyebrow { color:#168078; font-size:.72rem; letter-spacing:.15em; font-weight:800; text-transform:uppercase; margin-bottom:.35rem; }
.section-heading { color:#172B3A; font-family:'Manrope',sans-serif; font-size:1.45rem; font-weight:800; margin:0 0 .3rem; }
.section-description { color:#687D8C; font-size:.94rem; margin-bottom:1.1rem; }
.surface {
  background:#FFFFFF; border:1px solid #E3EAF0; border-radius:20px;
  padding:1.35rem 1.45rem; box-shadow:0 8px 24px rgba(20,48,67,.045);
}
.result-card {
  background:#fff; border:1px solid #E1E9EE; border-radius:20px;
  padding:1.45rem; min-height:150px; box-shadow:0 8px 24px rgba(20,48,67,.045);
}
.result-kicker { color:#718391; font-size:.72rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
.result-main { font-family:'Manrope',sans-serif; font-size:2rem; font-weight:800; margin:.45rem 0 .3rem; line-height:1.15; }
.result-sub { color:#718391; font-size:.85rem; }
.info-strip { background:#EAF3F5; border:1px solid #D8E7EB; color:#365568; border-radius:14px; padding:.85rem 1rem; font-size:.87rem; }

/* Inputs: ensure readable contrast */
.stTextArea textarea, .stTextInput input {
  background:#FFFFFF !important; color:#172B3A !important;
  border:1px solid #CFDCE4 !important; border-radius:13px !important;
  caret-color:#126B68 !important;
}
.stTextArea textarea::placeholder { color:#8999A5 !important; opacity:1 !important; }
[data-baseweb="select"] > div {
  background:#FFFFFF !important; color:#172B3A !important;
  border-color:#CFDCE4 !important; border-radius:12px !important;
}
[data-baseweb="select"] * { color:#172B3A !important; }
.stSelectbox label, .stTextArea label, .stFileUploader label { color:#263D4E !important; font-weight:700 !important; }
.stButton > button, .stDownloadButton > button {
  border-radius:12px !important; min-height:2.9rem !important;
  font-weight:800 !important; border:0 !important;
}
.stButton > button[kind="primary"], .stDownloadButton > button {
  background:linear-gradient(100deg,#C94F55,#AD3D4D) !important; color:white !important;
}
.stButton > button[kind="primary"]:hover { background:#A93D49 !important; }
.stProgress > div > div > div { background:#147D72; }
.stTabs [data-baseweb="tab-list"] { gap:.45rem; border-bottom:1px solid #DDE6EC; }
.stTabs [data-baseweb="tab"] { padding:.8rem 1.05rem; font-weight:800; color:#627887; }
.stTabs [aria-selected="true"] { color:#126B68 !important; border-bottom-color:#126B68 !important; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #E3EAF0; border-radius:15px; padding:.9rem 1rem; }
[data-testid="stDataFrame"] { border:1px solid #E3EAF0; border-radius:14px; overflow:hidden; }
.footer { border-top:1px solid #DEE7EC; margin-top:2.5rem; padding-top:1.2rem; color:#83929D; text-align:center; font-size:.82rem; }
.small-note { color:#718391; font-size:.84rem; line-height:1.55; }
</style>
""", unsafe_allow_html=True)


# ----------------------------- Model -----------------------------
class IndoBERTForSarcasm(nn.Module):
    """Arsitektur sama dengan class pada Notebook 03."""
    def __init__(self, model_name, projection_dim=128, dropout=0.1):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        # Build architecture from config; fine-tuned weights are loaded below.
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
        logits = self.classifier(self.dropout(pooled))
        projection = F.normalize(self.projection(pooled), p=2, dim=1)
        return logits, projection


def get_hf_token():
    try:
        return st.secrets.get("HF_TOKEN", None)
    except Exception:
        return os.environ.get("HF_TOKEN")


@st.cache_resource(show_spinner=False)
def load_model(repo_id: str, token: str | None):
    checkpoint_path = hf_hub_download(repo_id=repo_id, filename=CHECKPOINT_FILE, token=token)
    metadata_path = hf_hub_download(repo_id=repo_id, filename=METADATA_FILE, token=token)

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = meta.get("model_name", "indobenchmark/indobert-base-p1")
    projection_dim = int(meta.get("projection_dim", 128))
    dropout = float(meta.get("dropout", 0.1))
    max_length = int(meta.get("max_length", 128))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = IndoBERTForSarcasm(model_name, projection_dim, dropout)

    # Only use weights_only=False for the trusted checkpoint created by this project.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to("cpu")
    model.eval()
    return tokenizer, model, max_length, meta


def predict(texts, tokenizer, model, max_length, batch_size=8):
    clean_texts = ["" if pd.isna(x) else str(x) for x in texts]
    results = []
    for start in range(0, len(clean_texts), batch_size):
        batch = clean_texts[start:start + batch_size]
        encoded = tokenizer(batch, truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt")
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


def section_header(kicker, title, description):
    st.markdown(
        f'<div class="eyebrow">{kicker}</div><div class="section-heading">{title}</div>'
        f'<div class="section-description">{description}</div>',
        unsafe_allow_html=True,
    )


# ----------------------------- Load model -----------------------------
token = get_hf_token()
try:
    with st.spinner("Memuat model IndoSarcasm untuk sesi pertama..."):
        tokenizer, model, max_length, metadata = load_model(MODEL_REPO, token)
except Exception as exc:
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">Indonesian NLP · Model initialization</div>
      <h1>IndoSarcasm</h1>
      <p>Aplikasi sedang menyiapkan model klasifikasi sarkasme.</p>
    </div>
    """, unsafe_allow_html=True)
    st.error("Model belum berhasil dimuat.")
    st.warning("Periksa repository Hugging Face, file checkpoint dan metadata, token Read (jika private), serta versi Python dan library.")
    with st.expander("Lihat detail teknis"):
        st.exception(exc)
    st.stop()

source = metadata.get("source_dataset", "twitter")
method = metadata.get("method", "ce").upper()
seed = metadata.get("seed", "-")
best_epoch = metadata.get("best_epoch", "-")
val_f1 = metadata.get("validation_macro_f1")


# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("# 🔎 IndoSarcasm")
    st.caption("INDONESIAN SARCASM DETECTOR")
    st.markdown("---")
    st.markdown("**MODEL AKTIF**")
    st.markdown("### IndoBERT + " + html.escape(method))
    st.caption(f"Dataset sumber: {source.title()}")
    st.markdown("---")
    st.markdown("**PERFORMA CHECKPOINT**")
    st.metric("Validation Macro-F1", f"{float(val_f1):.4f}" if val_f1 is not None else "—")
    st.caption(f"Seed {seed} · Best epoch {best_epoch}")
    st.caption("Metrik validasi, bukan hasil test set.")
    st.markdown("---")
    st.caption("Inferensi dijalankan pada CPU server.")
    st.caption("Model: indobenchmark/indobert-base-p1")


# ----------------------------- Hero -----------------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">Natural Language Processing · Bahasa Indonesia</div>
  <h1>Kenali sarkasme<br>di balik sebuah kalimat.</h1>
  <p>Analisis teks berbahasa Indonesia menggunakan IndoBERT yang telah di-fine-tuning
  untuk mengklasifikasikan indikasi sarkasme dan non-sarkasme.</p>
  <span class="hero-chip">INDOBERT · BINARY TEXT CLASSIFICATION</span>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Workspace -----------------------------
tab_text, tab_csv, tab_info = st.tabs([
    "✍️  Analisis teks", "▤  Analisis CSV", "ⓘ  Tentang model"
])

with tab_text:
    section_header("TEXT CLASSIFICATION", "Uji sebuah kalimat",
                   "Masukkan teks atau pilih contoh untuk melihat hasil prediksi model.")
    left, right = st.columns([1.45, 0.75], gap="large")
    with left:
        with st.container(border=True):
            sample = st.selectbox(
                "Coba contoh kalimat",
                [
                    "Tulis sendiri...",
                    "Wah, cepat sekali pelayanannya, saya cuma menunggu dua jam.",
                    "Terima kasih atas bantuannya, pekerjaan saya jadi lebih mudah.",
                    "Hebat sekali, tugasnya baru diberikan lima menit sebelum dikumpulkan.",
                ],
            )
            initial = "" if sample == "Tulis sendiri..." else sample
            user_text = st.text_area(
                "Teks bahasa Indonesia",
                value=initial,
                height=165,
                placeholder="Contoh: Wah, luar biasa sekali, datang tepat waktu setelah acara selesai.",
                help="Gunakan kalimat lengkap agar konteks lebih mudah dipahami model.",
            )
            analyze = st.button(
                "Analisis kalimat  →",
                type="primary",
                use_container_width=True,
                disabled=not user_text.strip(),
            )
    with right:
        st.markdown("""
        <div class="surface">
          <div class="eyebrow">CARA MENGGUNAKAN</div>
          <h3 style="margin:.2rem 0 .65rem;">Tiga langkah sederhana</h3>
          <p style="color:#607687;margin:.35rem 0;">① Masukkan kalimat berbahasa Indonesia.</p>
          <p style="color:#607687;margin:.35rem 0;">② Klik tombol Analisis kalimat.</p>
          <p style="color:#607687;margin:.35rem 0;">③ Baca kelas prediksi dan probabilitasnya.</p>
          <hr style="border:0;border-top:1px solid #E5EBF0;margin:1rem 0;">
          <div class="eyebrow">KELAS PREDIKSI</div>
          <p style="margin:.35rem 0;"><b style="color:#147D64;">● Non-Sarkasme</b><br><span style="color:#718391;font-size:.85rem;">Tidak terdeteksi sebagai sarkasme.</span></p>
          <p style="margin:.65rem 0 0;"><b style="color:#C65353;">● Sarkasme</b><br><span style="color:#718391;font-size:.85rem;">Terindikasi sebagai sarkasme.</span></p>
        </div>
        """, unsafe_allow_html=True)

    if analyze:
        with st.spinner("Menganalisis kalimat..."):
            result = predict([user_text], tokenizer, model, max_length).iloc[0]
        pred_id = 1 if result["prediksi"] == "Sarkasme" else 0
        color = COLORS[pred_id]
        st.markdown("")
        section_header("PREDICTION RESULT", "Hasil analisis", "Prediksi model untuk teks yang dimasukkan.")
        c1, c2, c3 = st.columns([1.15, 1, 1])
        with c1:
            st.markdown(
                f'<div class="result-card"><div class="result-kicker">KELAS PREDIKSI</div>'
                f'<div class="result-main" style="color:{color};">{html.escape(result["prediksi"])}</div>'
                f'<div class="result-sub">Kelas dengan probabilitas tertinggi</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="result-card"><div class="result-kicker">CONFIDENCE</div>'
                f'<div class="result-main">{result["confidence"]:.1%}</div>'
                f'<div class="result-sub">Probabilitas kelas terpilih</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="result-card"><div class="result-kicker">PANJANG TEKS</div>'
                f'<div class="result-main">{len(user_text.split())} kata</div>'
                f'<div class="result-sub">Teks sebelum tokenisasi</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown("")
        with st.container(border=True):
            st.markdown("**Distribusi probabilitas kelas**")
            st.progress(float(result["prob_non_sarkasme"]),
                        text=f"Non-Sarkasme  ·  {result['prob_non_sarkasme']:.1%}")
            st.progress(float(result["prob_sarkasme"]),
                        text=f"Sarkasme  ·  {result['prob_sarkasme']:.1%}")
        st.caption("Confidence adalah probabilitas keluaran softmax, bukan jaminan bahwa prediksi benar.")

with tab_csv:
    section_header("BATCH CLASSIFICATION", "Analisis banyak teks sekaligus",
                   "Unggah dataset CSV, tentukan kolom teks, lalu unduh hasil klasifikasi.")
    uploaded = st.file_uploader("Unggah file CSV", type=["csv"], help="Gunakan file CSV dengan satu kolom yang berisi teks.")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            if data.empty:
                st.warning("File CSV tidak memiliki baris data.")
            else:
                st.markdown(f"**Pratinjau data · {len(data):,} baris**")
                st.dataframe(data.head(8), use_container_width=True, hide_index=True)
                text_column = st.selectbox("Pilih kolom yang berisi teks", data.columns.tolist())
                if st.button("Proses seluruh baris  →", type="primary", use_container_width=True):
                    with st.spinner(f"Menganalisis {len(data):,} teks..."):
                        predictions = predict(data[text_column].fillna("").astype(str).tolist(),
                                              tokenizer, model, max_length)
                    output = data.copy()
                    output["prediksi"] = predictions["prediksi"]
                    output["confidence"] = predictions["confidence"]
                    output["prob_non_sarkasme"] = predictions["prob_non_sarkasme"]
                    output["prob_sarkasme"] = predictions["prob_sarkasme"]
                    n_sarc = int((output["prediksi"] == "Sarkasme").sum())
                    n_non = len(output) - n_sarc
                    st.markdown("### Ringkasan hasil")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total teks", f"{len(output):,}")
                    m2.metric("Sarkasme", f"{n_sarc:,}")
                    m3.metric("Non-sarkasme", f"{n_non:,}")
                    st.dataframe(output, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Unduh hasil CSV  ↓",
                        data=output.to_csv(index=False).encode("utf-8-sig"),
                        file_name="hasil_prediksi_indosarcasm.csv",
                        mime="text/csv",
                        type="primary",
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"CSV tidak dapat diproses: {exc}")

with tab_info:
    section_header("RESEARCH INFORMATION", "Tentang IndoSarcasm",
                   "Informasi model, konfigurasi eksperimen, dan interpretasi keluaran.")
    st.markdown("""
    <div class="surface">
      <h3 style="margin-top:0;">IndoSarcasm Detector</h3>
      <p style="color:#607687;line-height:1.7;">
      IndoSarcasm merupakan prototipe penelitian Natural Language Processing (NLP)
      untuk mengidentifikasi indikasi sarkasme dalam teks berbahasa Indonesia.
      Sistem menggunakan arsitektur IndoBERT yang telah di-fine-tuning sebagai
      klasifikator biner.
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**KONFIGURASI MODEL**")
            st.write(f"**Base model:** `{metadata.get('model_name', 'indobenchmark/indobert-base-p1')}`")
            st.write(f"**Metode:** `{metadata.get('method', 'ce')}`")
            st.write(f"**Dataset sumber:** `{source}`")
            st.write(f"**Max sequence length:** `{max_length}`")
            st.write(f"**Seed:** `{seed}`")
            st.write(f"**Best epoch:** `{best_epoch}`")
    with right:
        with st.container(border=True):
            st.markdown("**INTERPRETASI KELAS**")
            st.write("**0 — Non-Sarkasme**")
            st.write("Teks diklasifikasikan sebagai non-sarkasme.")
            st.divider()
            st.write("**1 — Sarkasme**")
            st.write("Teks diklasifikasikan sebagai sarkasme.")
    st.info("Metrik yang ditampilkan pada panel samping adalah metrik validasi checkpoint, bukan hasil evaluasi test set. Confidence bukan ukuran akurasi.")
    st.markdown(f"**Repository model:** [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO})")

st.markdown('<div class="footer">INDOSARCASM DETECTOR · Indonesian NLP Research Prototype</div>',
            unsafe_allow_html=True)
