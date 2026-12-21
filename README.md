# IndoSarcasm Detector — Streamlit Prototype

Aplikasi prototipe klasifikasi sarkasme bahasa Indonesia menggunakan class `IndoBERTForSarcasm` yang disamakan dengan Notebook 03.

## Susunan folder

Letakkan folder `IndoSarcasm_Streamlit_Prototype` langsung di dalam folder proyek `Projek`, sejajar dengan `checkpoints`:

```text
Projek/
├── checkpoints/
│   └── indobert/
│       └── indobert_ce_twitter/
│           ├── best_model_fp16.pt
│           └── metadata.json
└── IndoSarcasm_Streamlit_Prototype/
    ├── app.py
    ├── requirements.txt
    └── README.md
```

Aplikasi otomatis membaca checkpoint dari `../checkpoints/indobert/`. Checkpoint yang memiliki `best_model_fp16.pt` dan `metadata.json` akan muncul pada pilihan sidebar. Default-nya `indobert_ce_twitter`.

## Menjalankan di Windows PowerShell

```powershell
cd "C:\Data Pribadi\Akademik\PJJ Pasca Amikom\MK\Data Science\Projek"
.\.venv\Scripts\Activate.ps1
pip install streamlit
streamlit run .\IndoSarcasm_Streamlit_Prototype\app.py
```

PyTorch dan Transformers diasumsikan sudah tersedia di `.venv` dari proses training. IndoBERT dimuat dengan `local_files_only=True`, sehingga model harus sudah ada di cache Hugging Face lokal.

## Catatan

- Model awal: IndoBERT CE Twitter (seed 42).
- Arsitektur classifier dan projection layer mengikuti Notebook 03.
- Model final dapat dipilih melalui sidebar setelah eksperimen selesai.
- Validation Macro-F1 bukan skor test.
- Confidence softmax bukan jaminan prediksi selalu benar.
