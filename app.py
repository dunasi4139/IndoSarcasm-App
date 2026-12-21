from pathlib import Path
import json
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
CHECKPOINT_ROOT = PROJECT_ROOT / 'checkpoints' / 'indobert'
DEFAULT_CATEGORY = 'indobert_ce_twitter'
LABELS = {0: 'Non-Sarkasme', 1: 'Sarkasme'}

st.set_page_config(page_title='IndoSarcasm Detector', page_icon='🔎', layout='wide')

# Arsitektur ini disamakan dengan class IndoBERTForSarcasm di Notebook 03.
class IndoBERTForSarcasm(nn.Module):
    def __init__(self, model_name, projection_dim=128, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name, local_files_only=True, use_kernels=False
        )
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)
        self.projection = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, projection_dim)
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if token_type_ids is not None:
            kwargs['token_type_ids'] = token_type_ids
        outputs = self.encoder(**kwargs)
        pooled = outputs.last_hidden_state[:, 0]
        logits = self.classifier(self.dropout(pooled))
        projection = F.normalize(self.projection(pooled), p=2, dim=1)
        return logits, projection


def find_checkpoints():
    found = {}
    if CHECKPOINT_ROOT.exists():
        for folder in sorted(CHECKPOINT_ROOT.iterdir()):
            meta_path = folder / 'metadata.json'
            weight_path = folder / 'best_model_fp16.pt'
            if folder.is_dir() and meta_path.exists() and weight_path.exists():
                try:
                    found[folder.name] = json.loads(meta_path.read_text(encoding='utf-8'))
                except Exception:
                    pass
    return found


@st.cache_resource(show_spinner='Memuat IndoBERT dan checkpoint...')
def load_checkpoint(category, meta_mtime, weight_mtime):
    folder = CHECKPOINT_ROOT / category
    meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    model_name = meta.get('model_name', 'indobenchmark/indobert-base-p1')
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = IndoBERTForSarcasm(
        model_name,
        projection_dim=int(meta.get('projection_dim', 128)),
        dropout=float(meta.get('dropout', 0.1))
    )
    state = torch.load(folder / 'best_model_fp16.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    return tokenizer, model, device, int(meta.get('max_length', 128)), meta


def infer(texts, tokenizer, model, device, max_length, batch_size=16):
    rows = []
    for start in range(0, len(texts), batch_size):
        chunk = [str(x) if pd.notna(x) else '' for x in texts[start:start + batch_size]]
        enc = tokenizer(chunk, truncation=True, max_length=max_length,
                        padding=True, return_tensors='pt')
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            if device.type == 'cuda':
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    logits, _ = model(**enc)
            else:
                logits, _ = model(**enc)
            probs = torch.softmax(logits.float(), dim=1).cpu()
        for text, prob in zip(chunk, probs):
            pred = int(prob.argmax().item())
            rows.append({
                'teks': text,
                'prediksi': LABELS[pred],
                'confidence': float(prob[pred]),
                'prob_non_sarkasme': float(prob[0]),
                'prob_sarkasme': float(prob[1])
            })
    return pd.DataFrame(rows)


# Sidebar
st.sidebar.title('IndoSarcasm')
st.sidebar.caption('INDONESIAN SARCASM DETECTION')
checkpoints = find_checkpoints()
if not checkpoints:
    st.error(f'Checkpoint tidak ditemukan di: {CHECKPOINT_ROOT}')
    st.stop()

# Sementara hanya satu model yang ditampilkan ke pengguna.
# Setelah eksperimen selesai, ubah DEFAULT_CATEGORY ke checkpoint final terpilih.
selected = DEFAULT_CATEGORY
if selected not in checkpoints:
    st.error(f'Checkpoint model awal {selected} belum tersedia.')
    st.stop()
meta = checkpoints[selected]
st.sidebar.markdown('---')
st.sidebar.write('**Model aktif: IndoBERT + CE**')
st.sidebar.write(f"**Dataset sumber:** {meta.get('source_dataset', '-')}")
st.sidebar.write(f"**Seed:** {meta.get('seed', '-')}")
st.sidebar.write(f"**Best epoch:** {meta.get('best_epoch', '-')}")
if meta.get('validation_macro_f1') is not None:
    st.sidebar.metric('Validation Macro-F1', f"{float(meta['validation_macro_f1']):.4f}")
st.sidebar.caption('Skor validation bukan skor test. Model final akan dipilih setelah seluruh eksperimen selesai.')

st.title('🔎 IndoSarcasm Detector')
st.write('Klasifikasi sarkasme bahasa Indonesia menggunakan IndoBERT hasil fine-tuning.')
st.info('Model awal prototype: IndoBERT + CE pada dataset Twitter. Model final akan dipilih setelah seluruh eksperimen dan evaluasi selesai.')

folder = CHECKPOINT_ROOT / selected
try:
    tokenizer, model, device, max_length, loaded_meta = load_checkpoint(
        selected, (folder / 'metadata.json').stat().st_mtime,
        (folder / 'best_model_fp16.pt').stat().st_mtime
    )
    st.caption(f'Perangkat: {device} · Checkpoint: {selected} · Max length: {max_length}')
except Exception as exc:
    st.error('Gagal memuat model. Periksa cache IndoBERT lokal dan kecocokan checkpoint.')
    st.exception(exc)
    st.stop()

tab_text, tab_csv, tab_info = st.tabs(['✍️ Prediksi Teks', '📄 Prediksi CSV', 'ℹ️ Tentang'])
with tab_text:
    st.subheader('Deteksi satu teks')
    text = st.text_area('Masukkan teks bahasa Indonesia', height=140,
                        placeholder='Contoh: Wah, cepat sekali pelayanannya, saya sampai menunggu dua jam.')
    if st.button('Analisis Teks', type='primary', disabled=not text.strip()):
        with st.spinner('Menganalisis teks...'):
            result = infer([text], tokenizer, model, device, max_length).iloc[0]
        c1, c2 = st.columns(2)
        c1.metric('Hasil klasifikasi', result['prediksi'])
        c2.metric('Confidence', f"{result['confidence']:.2%}")
        if result['prediksi'] == 'Sarkasme':
            st.warning('Teks terdeteksi sebagai sarkasme.')
        else:
            st.success('Teks terdeteksi sebagai non-sarkasme.')
        st.write('Probabilitas kelas')
        st.progress(result['prob_non_sarkasme'], text=f"Non-Sarkasme: {result['prob_non_sarkasme']:.2%}")
        st.progress(result['prob_sarkasme'], text=f"Sarkasme: {result['prob_sarkasme']:.2%}")
        st.caption('Confidence softmax bukan jaminan bahwa prediksi selalu benar.')

with tab_csv:
    st.subheader('Prediksi banyak teks dari CSV')
    uploaded = st.file_uploader('Unggah CSV', type=['csv'])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(10), use_container_width=True)
            if not len(df):
                st.warning('CSV tidak memiliki baris data.')
            else:
                col = st.selectbox('Pilih kolom teks', df.columns.tolist())
                if st.button('Analisis CSV', type='primary'):
                    with st.spinner(f'Menganalisis {len(df):,} baris...'):
                        pred = infer(df[col].fillna('').astype(str).tolist(), tokenizer, model, device, max_length)
                    output = df.copy()
                    for key in ['prediksi', 'confidence', 'prob_non_sarkasme', 'prob_sarkasme']:
                        output[key] = pred[key]
                    st.success(f'{len(output):,} teks selesai dianalisis.')
                    st.dataframe(output, use_container_width=True)
                    st.download_button('Unduh hasil CSV', output.to_csv(index=False).encode('utf-8-sig'),
                                       'hasil_prediksi_indosarcasm.csv', 'text/csv')
        except Exception as exc:
            st.error(f'CSV gagal dibaca: {exc}')

with tab_info:
    st.subheader('Tentang aplikasi')
    st.markdown('''
    - Model dasar: `indobenchmark/indobert-base-p1`.
    - Label `0`: Non-Sarkasme; label `1`: Sarkasme.
    - Checkpoint awal: IndoBERT CE Twitter, seed 42.
    - Model final akan ditetapkan setelah seluruh eksperimen selesai.
    - Nilai validation tidak boleh diperlakukan sebagai hasil evaluasi test.
    ''')

st.sidebar.markdown('---')
st.sidebar.caption('IndoSarcasm · Research Prototype')
