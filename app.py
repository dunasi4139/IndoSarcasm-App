
from pathlib import Path
import json
import os

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModel


# ============================================================
# KONFIGURASI
# ============================================================

MODEL_REPO = "Dunasi4139/indo-sarcasm-indobert"

DEFAULT_CATEGORY = "indobert_ce_twitter"

LABELS = {
    0: "Non-Sarkasme",
    1: "Sarkasme"
}

st.set_page_config(
    page_title="IndoSarcasm Detector",
    page_icon="🔎",
    layout="wide"
)


# ============================================================
# HUGGING FACE ACCESS
# ============================================================

def get_hf_token():
    """
    Mengambil token dari Streamlit Secrets.
    Jika repository public, token boleh tidak tersedia.
    """
    try:
        return st.secrets.get("HF_TOKEN", None)
    except Exception:
        return os.environ.get("HF_TOKEN")


def download_model_files():
    """
    Mengunduh checkpoint dan metadata dari Hugging Face.
    """

    token = get_hf_token()

    checkpoint_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="best_model_fp16.pt",
        token=token
    )

    metadata_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="metadata.json",
        token=token
    )

    return Path(checkpoint_path), Path(metadata_path)


# ============================================================
# ARSITEKTUR MODEL
# Harus sama dengan Notebook 03
# ============================================================

class IndoBERTForSarcasm(nn.Module):

    def __init__(
        self,
        model_name,
        projection_dim=128,
        dropout=0.1
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name,
            use_kernels=False
        )

        hidden = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(hidden, 2)

        self.projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, projection_dim)
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None
    ):

        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }

        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)

        pooled = outputs.last_hidden_state[:, 0]

        logits = self.classifier(
            self.dropout(pooled)
        )

        projection = F.normalize(
            self.projection(pooled),
            p=2,
            dim=1
        )

        return logits, projection


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource(show_spinner="Mengunduh dan memuat IndoBERT...")
def load_checkpoint():

    # Download checkpoint dari Hugging Face
    checkpoint_path, metadata_path = download_model_files()

    # Baca metadata
    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = meta.get(
        "model_name",
        "indobenchmark/indobert-base-p1"
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    # Buat arsitektur model
    model = IndoBERTForSarcasm(
        model_name=model_name,
        projection_dim=int(
            meta.get("projection_dim", 128)
        ),
        dropout=float(
            meta.get("dropout", 0.1)
        )
    )

    # Load checkpoint
    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state,
        strict=True
    )

    # Server Streamlit Cloud menggunakan CPU
    device = torch.device("cpu")

    model.to(device)
    model.eval()

    max_length = int(
        meta.get("max_length", 128)
    )

    return (
        tokenizer,
        model,
        device,
        max_length,
        meta
    )


# ============================================================
# INFERENCE
# ============================================================

def infer(
    texts,
    tokenizer,
    model,
    device,
    max_length,
    batch_size=8
):

    rows = []

    for start in range(
        0,
        len(texts),
        batch_size
    ):

        chunk = [
            str(x) if pd.notna(x) else ""
            for x in texts[start:start + batch_size]
        ]

        enc = tokenizer(
            chunk,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt"
        )

        enc = {
            k: v.to(device)
            for k, v in enc.items()
        }

        with torch.inference_mode():

            logits, _ = model(**enc)

            probs = torch.softmax(
                logits.float(),
                dim=1
            ).cpu()

        for text, prob in zip(chunk, probs):

            pred = int(prob.argmax().item())

            rows.append({
                "teks": text,
                "prediksi": LABELS[pred],
                "confidence": float(prob[pred]),
                "prob_non_sarkasme": float(prob[0]),
                "prob_sarkasme": float(prob[1])
            })

    return pd.DataFrame(rows)


# ============================================================
# SIDEBAR DAN LOAD MODEL
# ============================================================

st.sidebar.title("IndoSarcasm")

st.sidebar.caption(
    "INDONESIAN SARCASM DETECTION"
)

st.sidebar.markdown("---")

st.sidebar.write(
    "**Model aktif: IndoBERT + CE**"
)

st.sidebar.write(
    "**Dataset sumber:** Twitter"
)

st.sidebar.write(
    "**Repository:** Hugging Face"
)

try:

    tokenizer, model, device, max_length, meta = (
        load_checkpoint()
    )

except Exception as exc:

    st.error(
        "Gagal mengunduh atau memuat checkpoint IndoBERT."
    )

    st.error(
        "Pastikan repository Hugging Face dan nama file checkpoint benar."
    )

    st.exception(exc)

    st.stop()


# ============================================================
# INFORMASI MODEL
# ============================================================

st.sidebar.write(
    f"**Seed:** {meta.get('seed', '-')}"
)

st.sidebar.write(
    f"**Best epoch:** {meta.get('best_epoch', '-')}"
)

if meta.get("validation_macro_f1") is not None:

    st.sidebar.metric(
        "Validation Macro-F1",
        f"{float(meta['validation_macro_f1']):.4f}"
    )

st.sidebar.caption(
    "Skor validation bukan skor test. "
    "Model final akan dipilih setelah seluruh eksperimen selesai."
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Perangkat: CPU"
)

st.sidebar.caption(
    "IndoSarcasm · Research Prototype"
)


# ============================================================
# HALAMAN UTAMA
# ============================================================

st.title(
    "🔎 IndoSarcasm Detector"
)

st.write(
    "Klasifikasi sarkasme bahasa Indonesia "
    "menggunakan IndoBERT hasil fine-tuning."
)

st.info(
    "Model awal prototype: IndoBERT + CE pada dataset Twitter. "
    "Model final akan dipilih setelah seluruh eksperimen dan evaluasi selesai."
)

st.caption(
    f"Checkpoint: {MODEL_REPO} · "
    f"Max length: {max_length}"
)


# ============================================================
# TABS
# ============================================================

tab_text, tab_csv, tab_info = st.tabs([
    "✍️ Prediksi Teks",
    "📄 Prediksi CSV",
    "ℹ️ Tentang"
])


# ============================================================
# TAB 1: PREDIKSI TEKS
# ============================================================

with tab_text:

    st.subheader(
        "Deteksi satu teks"
    )

    text = st.text_area(
        "Masukkan teks bahasa Indonesia",
        height=140,
        placeholder=(
            "Contoh: Wah, cepat sekali pelayanannya, "
            "saya sampai menunggu dua jam."
        )
    )

    if st.button(
        "Analisis Teks",
        type="primary",
        disabled=not text.strip()
    ):

        with st.spinner(
            "Menganalisis teks..."
        ):

            result = infer(
                [text],
                tokenizer,
                model,
                device,
                max_length
            ).iloc[0]

        c1, c2 = st.columns(2)

        c1.metric(
            "Hasil klasifikasi",
            result["prediksi"]
        )

        c2.metric(
            "Confidence",
            f"{result['confidence']:.2%}"
        )

        if result["prediksi"] == "Sarkasme":

            st.warning(
                "Teks terdeteksi sebagai sarkasme."
            )

        else:

            st.success(
                "Teks terdeteksi sebagai non-sarkasme."
            )

        st.write(
            "Probabilitas kelas"
        )

        st.progress(
            float(result["prob_non_sarkasme"]),
            text=(
                "Non-Sarkasme: "
                f"{result['prob_non_sarkasme']:.2%}"
            )
        )

        st.progress(
            float(result["prob_sarkasme"]),
            text=(
                "Sarkasme: "
                f"{result['prob_sarkasme']:.2%}"
            )
        )

        st.caption(
            "Confidence softmax bukan jaminan "
            "bahwa prediksi selalu benar."
        )


# ============================================================
# TAB 2: PREDIKSI CSV
# ============================================================

with tab_csv:

    st.subheader(
        "Prediksi banyak teks dari CSV"
    )

    uploaded = st.file_uploader(
        "Unggah CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            df = pd.read_csv(uploaded)

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            if not len(df):

                st.warning(
                    "CSV tidak memiliki baris data."
                )

            else:

                col = st.selectbox(
                    "Pilih kolom teks",
                    df.columns.tolist()
                )

                if st.button(
                    "Analisis CSV",
                    type="primary"
                ):

                    with st.spinner(
                        f"Menganalisis {len(df):,} baris..."
                    ):

                        pred = infer(
                            df[col].fillna("").astype(str).tolist(),
                            tokenizer,
                            model,
                            device,
                            max_length
                        )

                    output = df.copy()

                    for key in [
                        "prediksi",
                        "confidence",
                        "prob_non_sarkasme",
                        "prob_sarkasme"
                    ]:

                        output[key] = pred[key]

                    st.success(
                        f"{len(output):,} teks selesai dianalisis."
                    )

                    st.dataframe(
                        output,
                        use_container_width=True
                    )

                    st.download_button(
                        "Unduh hasil CSV",
                        output.to_csv(
                            index=False
                        ).encode("utf-8-sig"),
                        "hasil_prediksi_indosarcasm.csv",
                        "text/csv"
                    )

        except Exception as exc:

            st.error(
                f"CSV gagal dibaca: {exc}"
            )


# ============================================================
# TAB 3: INFORMASI
# ============================================================

with tab_info:

    st.subheader(
        "Tentang aplikasi"
    )

    st.markdown("""
    - Model dasar: `indobenchmark/indobert-base-p1`.
    - Label `0`: Non-Sarkasme.
    - Label `1`: Sarkasme.
    - Checkpoint awal: IndoBERT CE Twitter, seed 42.
    - Model diunduh dari Hugging Face Hub.
    - Model final akan ditetapkan setelah seluruh eksperimen selesai.
    - Nilai validation tidak boleh diperlakukan sebagai hasil evaluasi test.
    """)

    st.markdown("---")

    st.write(
        "**Sumber model:**"
    )

    st.markdown(
        "[Dunasi4139/indo-sarcasm-indobert]"
        "(https://huggingface.co/Dunasi4139/indo-sarcasm-indobert)"
    )
