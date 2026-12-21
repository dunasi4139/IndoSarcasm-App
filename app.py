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
# IndoSarcasm Detector | Data Science Project
# Arsitektur mengikuti Notebook 03.
# ============================================================

MODEL_REPO = "Dunasi4139/indo-sarcasm-indobert"
CHECKPOINT_FILE = "best_model_fp16.pt"
METADATA_FILE = "metadata.json"

LABELS = {0: "Non-Sarkasme", 1: "Sarkasme"}
COLORS = {0: "#137A63", 1: "#C34F55"}

st.set_page_config(
    page_title="IndoSarcasm | Deteksi Sarkasme",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Design -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root {
 --ink:#172B3A; --muted:#657987; --line:#E1E9EF;
 --teal:#126B68; --paper:#F4F7FA;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(180deg,#F4F7FA 0%,#FFFFFF 70%); color:var(--ink); }
.block-container {
 max-width:none !important; width:100% !important;
 padding:3.8rem clamp(1.1rem,4.2vw,5rem) 3rem !important;
}
[data-testid="stSidebar"] { background:#102B3A; border-right:1px solid #244454; }
[data-testid="stSidebar"] * { color:#EDF4F7; }
[data-testid="stSidebar"] [data-testid="stMetric"] { background:#183B4B; border:1px solid #315565; border-radius:15px; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color:#B9CCD4 !important; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color:#FFFFFF !important; }
[data-testid="stSidebar"] hr { border-color:#355565; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#B9CCD4 !important; }
[data-testid="stHeader"] { background:rgba(244,247,250,.94); }
h1,h2,h3 { font-family:'Manrope','DM Sans',sans-serif !important; color:#172B3A; }
p, label, .stMarkdown { color:#34495A; }

/* Header */
.project-bar {
 display:flex; align-items:center; justify-content:space-between; gap:1rem;
 margin:0 0 1.15rem; padding:.2rem .15rem;
}
.project-label {
 display:inline-flex; align-items:center; gap:.55rem;
 color:#176C68; font-size:.76rem; font-weight:800;
 letter-spacing:.15em; text-transform:uppercase;
}
.project-dot { width:9px; height:9px; border-radius:50%; background:#1A8B7E; display:inline-block; }
.project-meta { color:#7C8D98; font-size:.82rem; font-weight:600; }

.hero {
 position:relative; overflow:hidden; width:100%;
 background:linear-gradient(112deg,#102F43 0%,#135D65 57%,#168477 100%);
 padding:clamp(2rem,4vw,3.5rem); border-radius:26px;
 color:white; margin-bottom:1.5rem;
 box-shadow:0 18px 45px rgba(16,47,67,.15);
}
.hero:before {
 content:""; position:absolute; width:390px; height:390px; right:-115px; top:-210px;
 border:1px solid rgba(255,255,255,.18); border-radius:50%;
 box-shadow:0 0 0 38px rgba(255,255,255,.035),0 0 0 82px rgba(255,255,255,.025);
}
.hero-kicker { color:#BDE7DF; font-size:.75rem; letter-spacing:.17em; font-weight:800; text-transform:uppercase; }
.hero h1 {
 color:#FFFFFF !important; font-size:clamp(2.25rem,4.6vw,4rem);
 line-height:1.08; margin:.75rem 0 1rem; font-weight:800; max-width:900px;
}
.hero p { color:#E3F0F1 !important; max-width:790px; font-size:1.03rem; line-height:1.75; margin:0; }
.hero-chip {
 display:inline-block; margin-top:1.35rem; border:1px solid rgba(255,255,255,.3);
 color:#F4FFFC; border-radius:99px; padding:.48rem .88rem;
 font-size:.76rem; font-weight:800; letter-spacing:.04em;
}

/* Main content */
.stTabs [data-baseweb="tab-list"] { gap:.55rem; border-bottom:1px solid #DDE6EC; }
.stTabs [data-baseweb="tab"] { padding:.85rem 1.05rem; font-weight:800; color:#657987; }
.stTabs [aria-selected="true"] { color:#126B68 !important; border-bottom-color:#126B68 !important; }
.eyebrow { color:#167A73; font-size:.72rem; letter-spacing:.16em; font-weight:800; text-transform:uppercase; margin-bottom:.35rem; }
.section-heading { color:#172B3A; font-family:'Manrope',sans-serif; font-size:1.55rem; font-weight:800; margin:0 0 .35rem; }
.section-description { color:#6B7F8D; font-size:.96rem; margin-bottom:1.2rem; line-height:1.6; }
.panel {
 background:#FFFFFF; border:1px solid #E2EAF0; border-radius:20px;
 padding:1.35rem 1.45rem; box-shadow:0 8px 24px rgba(20,48,67,.045);
}
.result-card {
 background:#FFFFFF; border:1px solid #E1E9EE; border-radius:19px;
 padding:1.35rem; min-height:145px; box-shadow:0 8px 24px rgba(20,48,67,.045);
}
.result-kicker { color:#718391; font-size:.72rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
.result-main { font-family:'Manrope',sans-serif; font-size:1.9rem; font-weight:800; margin:.5rem 0 .3rem; line-height:1.15; }
.result-sub { color:#718391; font-size:.85rem; line-height:1.5; }
.info-strip { background:#EAF3F5; border:1px solid #D8E7EB; color:#365568; border-radius:14px; padding:.9rem 1rem; font-size:.88rem; }

/* Inputs and tables: high contrast */
.stTextArea textarea, .stTextInput input {
 background:#FFFFFF !important; color:#172B3A !important;
 border:1px solid #C9D8E1 !important; border-radius:13px !important;
 caret-color:#126B68 !important;
}
.stTextArea textarea::placeholder { color:#82939E !important; opacity:1 !important; }
[data-baseweb="select"] > div {
 background:#FFFFFF !important; color:#172B3A !important;
 border-color:#C9D8E1 !important; border-radius:12px !important;
}
[data-baseweb="select"] * { color:#172B3A !important; }
.stSelectbox label, .stTextArea label, .stFileUploader label { color:#263D4E !important; font-weight:700 !important; }
.stButton > button, .stDownloadButton > button {
 border-radius:12px !important; min-height:3rem !important;
 font-weight:800 !important; border:0 !important;
}
.stButton > button[kind="primary"], .stDownloadButton > button {
 background:linear-gradient(100deg,#C94F55,#AD3D4D) !important; color:#FFFFFF !important;
}
.stButton > button[kind="primary"]:hover { background:#A93D49 !important; }
.stProgress > div > div > div { background:#147D72; }
div[data-testid="stMetric"] { background:#FFFFFF; border:1px solid #E3EAF0; border-radius:15px; padding:.9rem 1rem; }
[data-testid="stDataFrame"] { border:1px solid #E3EAF0; border-radius:14px; overflow:hidden; }
.footer {
 border-top:1px solid #DEE7EC; margin-top:2.7rem; padding-top:1.2rem;
 color:#82919C; text-align:center; font-size:.82rem;
}
@media (max-width: 700px) {
 .block-container { padding:2.8rem 1rem 2rem !important; }
 .hero { border-radius:19px; padding:1.65rem; }
 .hero h1 { font-size:2.2rem; }
 .project-meta { display:none; }
}
</style>
""", unsafe_allow_html=True)


# ----------------------------- Model -----------------------------
class IndoBERTForSarcasm(nn.Module):
    """Arsitektur sama dengan class pada Notebook 03."""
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

    # Checkpoint dibuat dari eksperimen training milik proyek ini.
    # weights_only=False hanya digunakan untuk file tepercaya tersebut.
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
        encoded = tokenizer(
            batch, truncation=True, max_length=max_length,
            padding=True, return_tensors="pt"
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


def section_header(kicker, title, description):
    st.markdown(
        f'<div class="eyebrow">{kicker}</div>'
        f'<div class="section-heading">{title}</div>'
        f'<div class="section-description">{description}</div>',
        unsafe_allow_html=True,
    )


# ----------------------------- Project heading -----------------------------
st.markdown("""
<div class="project-bar">
  <div class="project-label"><span class="project-dot"></span> DATA SCIENCE</div>
  <div class="project-meta">Data Science · Bahasa Indonesia</div>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Load model -----------------------------
try:
    with st.spinner("Menyiapkan model klasifikasi IndoBERT..."):
        tokenizer, model, max_length, metadata = load_model(MODEL_REPO, get_hf_token())
except Exception as exc:
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">DATA SCIENCE</div>
      <h1>IndoSarcasm Detector</h1>
      <p>Sistem klasifikasi sarkasme pada teks berbahasa Indonesia.</p>
    </div>
    """, unsafe_allow_html=True)
    st.error("Model belum berhasil dimuat.")
    st.warning("Periksa repository Hugging Face, file checkpoint dan metadata, token Read jika repository bersifat private, serta kompatibilitas library.")
    with st.expander("Detail teknis"):
        st.exception(exc)
    st.stop()

# ----------------------------- Model information sidebar -----------------------------
model_name = metadata.get("model_name", "indobenchmark/indobert-base-p1")
method = str(metadata.get("method", "CE")).upper()
source_dataset = str(metadata.get("source_dataset", "Twitter")).title()
eval_score = metadata.get("validation_macro_f1")

with st.sidebar:
    st.markdown("# 🔎 IndoSarcasm")
    st.caption("INDONESIAN SARCASM DETECTOR")
    st.markdown("---")
    st.markdown("**MODEL YANG DIGUNAKAN**")
    st.markdown("### IndoBERT + " + method)
    st.caption(f"Dataset sumber: {source_dataset}")
    st.markdown(
        f"<div style='font-size:.78rem;color:#C5D6DE;overflow-wrap:anywhere'>{html.escape(model_name)}</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**METRIK EVALUASI**")
    if eval_score is not None:
        st.metric("Macro-F1", f"{float(eval_score):.4f}")
    else:
        st.caption("Metrik evaluasi tidak tersedia pada metadata.")
    st.markdown("---")
    st.caption("Klasifikasi teks bahasa Indonesia")
    st.caption("Inferensi model dijalankan pada server.")

st.markdown("""
<div class="hero">
  <div class="hero-kicker">DATA SCIENCE · BAHASA INDONESIA</div>
  <h1>Kenali sarkasme<br>di balik sebuah kalimat.</h1>
  <p>Analisis teks berbahasa Indonesia menggunakan model IndoBERT yang telah melalui
  proses fine-tuning untuk mengklasifikasikan indikasi sarkasme dan non-sarkasme.</p>
  <span class="hero-chip">INDOBERT · BINARY TEXT CLASSIFICATION</span>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Workspace -----------------------------
tab_text, tab_csv, tab_info = st.tabs([
    "✍️  Analisis teks", "▤  Analisis CSV", "ⓘ  Tentang sistem"
])

with tab_text:
    section_header(
        "TEXT CLASSIFICATION",
        "Analisis sebuah kalimat",
        "Masukkan teks berbahasa Indonesia untuk mengetahui hasil klasifikasi model."
    )
    left, right = st.columns([1.5, 0.8], gap="large")
    with left:
        with st.container(border=True):
            sample = st.selectbox(
                "Contoh kalimat (opsional)",
                [
                    "Tulis kalimat sendiri...",
                    "Wah, cepat sekali pelayanannya, saya cuma menunggu dua jam.",
                    "Terima kasih atas bantuannya, pekerjaan saya jadi lebih mudah.",
                    "Hebat sekali, tugasnya baru diberikan lima menit sebelum dikumpulkan.",
                ],
            )
            initial_text = "" if sample == "Tulis kalimat sendiri..." else sample
            user_text = st.text_area(
                "Teks yang akan dianalisis",
                value=initial_text,
                height=170,
                placeholder="Ketik atau tempel kalimat bahasa Indonesia di sini...",
            )
            analyze = st.button(
                "Analisis kalimat  →",
                type="primary",
                use_container_width=True,
                disabled=not user_text.strip(),
            )
    with right:
        st.markdown("""
        <div class="panel">
          <div class="eyebrow">PANDUAN PENGGUNAAN</div>
          <h3 style="margin:.2rem 0 .8rem;">Bagaimana cara kerja?</h3>
          <p style="color:#637987;margin:.45rem 0;">01 &nbsp; Masukkan kalimat berbahasa Indonesia.</p>
          <p style="color:#637987;margin:.45rem 0;">02 &nbsp; Jalankan analisis menggunakan tombol.</p>
          <p style="color:#637987;margin:.45rem 0;">03 &nbsp; Amati kelas prediksi dan probabilitas.</p>
          <hr style="border:0;border-top:1px solid #E5EBF0;margin:1rem 0;">
          <div class="eyebrow">KATEGORI KLASIFIKASI</div>
          <p style="margin:.45rem 0;"><b style="color:#137A63;">● Non-Sarkasme</b><br><span style="color:#718391;font-size:.86rem;">Teks diklasifikasikan sebagai non-sarkasme.</span></p>
          <p style="margin:.7rem 0 0;"><b style="color:#C34F55;">● Sarkasme</b><br><span style="color:#718391;font-size:.86rem;">Teks terindikasi sebagai sarkasme.</span></p>
        </div>
        """, unsafe_allow_html=True)

    if analyze:
        with st.spinner("Menganalisis teks..."):
            result = predict([user_text], tokenizer, model, max_length).iloc[0]
        pred_id = 1 if result["prediksi"] == "Sarkasme" else 0
        color = COLORS[pred_id]
        st.markdown("")
        section_header("HASIL KLASIFIKASI", "Hasil analisis", "Berikut keluaran model untuk kalimat yang dimasukkan.")
        c1, c2, c3 = st.columns([1.15, 1, 1])
        with c1:
            st.markdown(
                f'<div class="result-card"><div class="result-kicker">HASIL PREDIKSI</div>'
                f'<div class="result-main" style="color:{color};">{html.escape(result["prediksi"])}</div>'
                f'<div class="result-sub">Kategori dengan probabilitas tertinggi</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="result-card"><div class="result-kicker">TINGKAT KEYAKINAN MODEL</div>'
                f'<div class="result-main">{result["confidence"]:.1%}</div>'
                f'<div class="result-sub">Probabilitas kelas terpilih</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="result-card"><div class="result-kicker">PANJANG TEKS</div>'
                f'<div class="result-main">{len(user_text.split())} kata</div>'
                f'<div class="result-sub">Jumlah kata pada masukan</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown("")
        with st.container(border=True):
            st.markdown("**Distribusi probabilitas**")
            st.progress(float(result["prob_non_sarkasme"]),
                        text=f"Non-Sarkasme · {result['prob_non_sarkasme']:.1%}")
            st.progress(float(result["prob_sarkasme"]),
                        text=f"Sarkasme · {result['prob_sarkasme']:.1%}")
        st.caption("Hasil merupakan prediksi model dan perlu dipahami sesuai konteks kalimat.")

with tab_csv:
    section_header(
        "BATCH CLASSIFICATION",
        "Analisis banyak teks sekaligus",
        "Unggah file CSV, pilih kolom teks, kemudian proses dan unduh hasil klasifikasi."
    )
    uploaded = st.file_uploader("Unggah file CSV", type=["csv"], help="File CSV harus memiliki kolom berisi teks.")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            if data.empty:
                st.warning("File CSV tidak memiliki baris data.")
            else:
                st.markdown(f"**Pratinjau data · {len(data):,} baris**")
                st.dataframe(data.head(8), use_container_width=True, hide_index=True)
                text_column = st.selectbox("Pilih kolom yang berisi teks", data.columns.tolist())
                if st.button("Proses seluruh data  →", type="primary", use_container_width=True):
                    with st.spinner(f"Menganalisis {len(data):,} teks..."):
                        predictions = predict(
                            data[text_column].fillna("").astype(str).tolist(),
                            tokenizer, model, max_length
                        )
                    output = data.copy()
                    output["prediksi"] = predictions["prediksi"]
                    output["confidence"] = predictions["confidence"]
                    output["prob_non_sarkasme"] = predictions["prob_non_sarkasme"]
                    output["prob_sarkasme"] = predictions["prob_sarkasme"]
                    n_sarc = int((output["prediksi"] == "Sarkasme").sum())
                    n_non = len(output) - n_sarc
                    st.markdown("### Ringkasan klasifikasi")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total teks", f"{len(output):,}")
                    m2.metric("Sarkasme", f"{n_sarc:,}")
                    m3.metric("Non-sarkasme", f"{n_non:,}")
                    st.dataframe(output, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Unduh hasil klasifikasi CSV  ↓",
                        data=output.to_csv(index=False).encode("utf-8-sig"),
                        file_name="hasil_klasifikasi_indosarcasm.csv",
                        mime="text/csv",
                        type="primary",
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"File CSV tidak dapat diproses: {exc}")

with tab_info:
    section_header(
        "INFORMASI SISTEM",
        "Tentang IndoSarcasm Detector",
        "Gambaran singkat sistem klasifikasi dan teknologi yang digunakan."
    )
    st.markdown("""
    <div class="panel">
      <h3 style="margin-top:0;">IndoSarcasm Detector</h3>
      <p style="color:#637987;line-height:1.75;">
      IndoSarcasm Detector merupakan aplikasi klasifikasi teks untuk mengidentifikasi
      indikasi sarkasme dalam bahasa Indonesia. Sistem menggunakan IndoBERT yang telah
      melalui proses fine-tuning dan menghasilkan dua kategori klasifikasi.
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**TEKNOLOGI**")
            st.write("- Data Science")
            st.write("- IndoBERT: `indobenchmark/indobert-base-p1`")
            st.write("- Klasifikasi teks biner")
            st.write("- Pemrosesan teks bahasa Indonesia")
    with right:
        with st.container(border=True):
            st.markdown("**KATEGORI OUTPUT**")
            st.write("**0 — Non-Sarkasme**")
            st.write("Teks dikelompokkan ke dalam kelas non-sarkasme.")
            st.divider()
            st.write("**1 — Sarkasme**")
            st.write("Teks dikelompokkan ke dalam kelas sarkasme.")
    st.markdown(f"**Model yang digunakan:** [IndoBERT](https://huggingface.co/indobenchmark/indobert-base-p1)")

st.markdown(
    '<div class="footer"><b>INDOSARCASM DETECTOR</b> &nbsp;·&nbsp; Data Science'
    '<br>Data Science · Bahasa Indonesia</div>',
    unsafe_allow_html=True,
)
