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
