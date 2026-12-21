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
from transformers import AutoTokenizer, AutoModel


# ============================================================
# IndoSarcasm Detector | Production-style research prototype
# Model architecture follows Notebook 03 exactly.
# ============================================================

MODEL_REPO = "Dunasi4139/indo-sarcasm-indobert"
CHECKPOINT_FILE = "best_model_fp16.pt"
METADATA_FILE = "metadata.json"

LABELS = {0: "Non-Sarkasme", 1: "Sarkasme"}
LABEL_COLORS = {0: "#16856b", 1: "#c45b45"}

st.set_page_config(
    page_title="IndoSarcasm | Deteksi Sarkasme",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
:root { --ink:#172b3a; --muted:#647789; --teal:#167d78; --teal2:#e8f4f2; --line:#e3ebef; --paper:#f6f9fb; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(180deg,#f5f9fb 0%,#ffffff 48%); color:var(--ink); }
.block-container { max-width:1180px; padding-top:2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#102b3b; }
[data-testid="stSidebar"] * { color:#edf5f7 !important; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color:#ffffff !important; }
[data-testid="stSidebar"] hr { border-color:#355363; }
.hero { background:linear-gradient(120deg,#12384a 0%,#176c70 58%,#238b82 100%); padding:2.15rem 2.3rem; border-radius:22px; color:white; margin-bottom:1.3rem; box-shadow:0 14px 34px rgba(18,56,74,.13); }
.hero-kicker { font-size:.76rem; letter-spacing:.16em; text-transform:uppercase; font-weight:800; color:#bce4df; margin-bottom:.65rem; }
.hero h1 { font-family:'Plus Jakarta Sans',sans-serif; font-size:2.25rem; line-height:1.15; margin:0 0 .65rem 0; color:white; font-weight:800; }
.hero p { margin:0; max-width:720px; color:#e2f0f0; font-size:1rem; line-height:1.65; }
.pill { display:inline-block; margin-top:1.15rem; padding:.38rem .72rem; border:1px solid rgba(255,255,255,.28); border-radius:999px; color:#f2fbfa; font-size:.78rem; font-weight:700; }
.section-title { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.16rem; font-weight:800; color:#183448; margin:.3rem 0 .25rem 0; }
.section-sub { color:#718392; font-size:.9rem; margin-bottom:1rem; }
.panel { background:white; border:1px solid var(--line); border-radius:17px; padding:1.15rem 1.25rem; box-shadow:0 5px 18px rgba(21,55,73,.035); }
.result-card { border:1px solid var(--line); border-radius:18px; padding:1.35rem; background:#fff; }
.result-label { font-size:.76rem; text-transform:uppercase; letter-spacing:.12em; color:#738493; font-weight:800; }
.result-value { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.7rem; font-weight:800; margin:.35rem 0 .25rem 0; }
.result-note { color:#718392; font-size:.86rem; }
.stButton > button { border-radius:11px; min-height:2.8rem; font-weight:700; }
.stTextArea textarea { border-radius:12px; }
.stTabs [data-baseweb="tab-list"] { gap:.45rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { border-radius:10px 10px 0 0; padding:.75rem 1rem; font-weight:700; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:.85rem 1rem; }
.footer { border-top:1px solid var(--line); margin-top:2.2rem; padding-top:1rem; color:#83919c; font-size:.8rem; text-align:center; }
.small-muted { color:#7b8b97; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)


# ----------------------------- Model -----------------------------
class IndoBERTForSarcasm(nn.Module):
    """Arsitektur sama dengan class pada Notebook 03."""
    def __init__(self, model_name, projection_dim=128, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name,
            use_kernels=False,
            weights_only=False,
        )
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

    # Checkpoint ini adalah state_dict hasil training milik pemilik aplikasi.
    # weights_only=False diperlukan untuk format serialisasi PyTorch legacy.
    # Jangan gunakan pola ini untuk checkpoint dari sumber yang tidak dipercaya.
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


# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## 🔎 IndoSarcasm")
    st.caption("INDONESIAN SARCASM DETECTION")
    st.markdown("---")
    st.markdown("**MODEL YANG DIGUNAKAN**")
    st.markdown("IndoBERT + Cross-Entropy")
    st.markdown('<span class="small-muted">Fine-tuned pada dataset Twitter Indonesia</span>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**INFORMASI CHECKPOINT**")

# ----------------------------- Header -----------------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">Natural Language Processing · Bahasa Indonesia</div>
  <h1>IndoSarcasm Detector</h1>
  <p>Identifikasi indikasi sarkasme dalam teks berbahasa Indonesia menggunakan model IndoBERT yang telah melalui proses fine-tuning.</p>
  <span class="pill">IndoBERT · Binary Text Classification</span>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Load -----------------------------
token = get_hf_token()
try:
    with st.spinner("Menyiapkan model IndoBERT untuk pertama kali..."):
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

source = metadata.get("source_dataset", "twitter")
method = metadata.get("method", "ce").upper()
seed = metadata.get("seed", "-")
best_epoch = metadata.get("best_epoch", "-")
val_f1 = metadata.get("validation_macro_f1")

with st.sidebar:
    st.metric("Validation Macro-F1", f"{float(val_f1):.4f}" if val_f1 is not None else "—")
    st.caption(f"Metode: {method} · Seed: {seed}")
    st.caption(f"Best epoch: {best_epoch}")
    st.caption("Nilai di atas merupakan metrik validasi, bukan hasil pengujian test set.")
    st.markdown("---")
    st.caption("Model berjalan pada CPU server.")

# ----------------------------- Main tabs -----------------------------
tab_single, tab_batch, tab_about = st.tabs([
    "✍️  Analisis Teks",
    "📁  Analisis CSV",
    "ⓘ  Informasi Model",
])

with tab_single:
    st.markdown('<div class="section-title">Uji sebuah kalimat</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Masukkan kalimat atau unggahan teks berbahasa Indonesia untuk memperoleh hasil klasifikasi.</div>', unsafe_allow_html=True)

    sample = st.selectbox(
        "Contoh teks (opsional)",
        [
            "Pilih contoh...",
            "Wah, cepat sekali pelayanannya, saya cuma menunggu dua jam.",
            "Terima kasih atas bantuannya, pekerjaan saya jadi lebih mudah.",
            "Hebat sekali, tugasnya baru diberikan lima menit sebelum dikumpulkan.",
        ],
    )
    default_text = "" if sample == "Pilih contoh..." else sample
    user_text = st.text_area(
        "Teks yang akan dianalisis",
        value=default_text,
        height=135,
        placeholder="Contoh: Wah, luar biasa sekali, datang tepat waktu setelah acara selesai.",
        label_visibility="visible",
    )

    col_btn, col_hint = st.columns([1, 2])
    with col_btn:
        analyze = st.button(
            "Analisis sekarang  →",
            type="primary",
            use_container_width=True,
            disabled=not user_text.strip(),
        )
    with col_hint:
        st.markdown('<div class="small-muted">Hasil merupakan prediksi model, bukan penilaian mutlak terhadap maksud penulis.</div>', unsafe_allow_html=True)

    if analyze:
        with st.spinner("Menganalisis teks..."):
            result = predict([user_text], tokenizer, model, max_length).iloc[0]
        pred_id = 1 if result["prediksi"] == "Sarkasme" else 0
        color = LABEL_COLORS[pred_id]
        st.markdown("---")
        st.markdown('<div class="section-title">Hasil analisis</div>', unsafe_allow_html=True)
        left, right = st.columns([1.15, 1])
        with left:
            st.markdown(
                f"""
                <div class="result-card">
                  <div class="result-label">Klasifikasi model</div>
                  <div class="result-value" style="color:{color};">{html.escape(result['prediksi'])}</div>
                  <div class="result-note">Prediksi berdasarkan probabilitas kelas tertinggi.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(
                f"""
                <div class="result-card">
                  <div class="result-label">Confidence model</div>
                  <div class="result-value">{result['confidence']:.1%}</div>
                  <div class="result-note">Probabilitas softmax untuk kelas terpilih.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.write("")
        st.markdown("**Distribusi probabilitas kelas**")
        st.progress(float(result["prob_non_sarkasme"]), text=f"Non-Sarkasme · {result['prob_non_sarkasme']:.1%}")
        st.progress(float(result["prob_sarkasme"]), text=f"Sarkasme · {result['prob_sarkasme']:.1%}")
        st.caption("Catatan: confidence tidak sama dengan akurasi dan tidak menjamin prediksi selalu benar.")

with tab_batch:
    st.markdown('<div class="section-title">Analisis sekumpulan teks</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Unggah CSV, pilih kolom yang berisi teks, lalu jalankan klasifikasi untuk seluruh baris.</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"], help="File harus memiliki satu kolom yang berisi teks.")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            if data.empty:
                st.warning("File CSV tidak memiliki baris data.")
            else:
                st.markdown(f"**Pratinjau data:** {len(data):,} baris")
                st.dataframe(data.head(8), use_container_width=True)
                text_column = st.selectbox("Pilih kolom teks", data.columns.tolist())
                if st.button("Proses seluruh data", type="primary"):
                    with st.spinner(f"Menganalisis {len(data):,} teks..."):
                        predictions = predict(
                            data[text_column].fillna("").astype(str).tolist(),
                            tokenizer,
                            model,
                            max_length,
                        )
                    output = data.copy()
                    output["prediksi"] = predictions["prediksi"]
                    output["confidence"] = predictions["confidence"]
                    output["prob_non_sarkasme"] = predictions["prob_non_sarkasme"]
                    output["prob_sarkasme"] = predictions["prob_sarkasme"]
                    count_sarcasm = int((output["prediksi"] == "Sarkasme").sum())
                    count_non = len(output) - count_sarcasm
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total teks", f"{len(output):,}")
                    m2.metric("Sarkasme", f"{count_sarcasm:,}")
                    m3.metric("Non-sarkasme", f"{count_non:,}")
                    st.dataframe(output, use_container_width=True)
                    st.download_button(
                        "Unduh hasil analisis CSV",
                        data=output.to_csv(index=False).encode("utf-8-sig"),
                        file_name="hasil_prediksi_indosarcasm.csv",
                        mime="text/csv",
                        type="primary",
                    )
        except Exception as exc:
            st.error(f"CSV tidak dapat diproses: {exc}")

with tab_about:
    st.markdown('<div class="section-title">Tentang IndoSarcasm</div>', unsafe_allow_html=True)
    st.markdown(
        "IndoSarcasm merupakan prototipe klasifikasi teks untuk mengidentifikasi indikasi "
        "sarkasme dalam bahasa Indonesia. Sistem menggunakan IndoBERT yang telah di-fine-tune "
        "pada data berlabel dengan dua kelas keluaran."
    )
    a, b = st.columns(2)
    with a:
        st.markdown("**Konfigurasi model**")
        st.write(f"- Model dasar: `{metadata.get('model_name', 'indobenchmark/indobert-base-p1')}`")
        st.write(f"- Metode pelatihan: `{metadata.get('method', 'ce')}`")
        st.write(f"- Dataset sumber: `{source}`")
        st.write(f"- Panjang maksimum: `{max_length}` token")
        st.write(f"- Seed: `{seed}`")
    with b:
        st.markdown("**Interpretasi kelas**")
        st.write("- `0` — Non-Sarkasme")
        st.write("- `1` — Sarkasme")
        st.write("- Confidence ditampilkan sebagai probabilitas softmax.")
        st.write("- Hasil prediksi perlu ditafsirkan sesuai konteks.")
    st.info(
        "Metrik validasi yang ditampilkan pada sidebar hanya menggambarkan performa pada "
        "data validasi. Evaluasi akhir harus merujuk pada hasil test dan pengujian lintas-domain."
    )
    st.markdown("**Repositori model**")
    st.markdown(f"[{MODEL_REPO}](https://huggingface.co/{MODEL_REPO})")

st.markdown(
    '<div class="footer">IndoSarcasm Detector · Indonesian NLP Research Prototype</div>',
    unsafe_allow_html=True,
)
