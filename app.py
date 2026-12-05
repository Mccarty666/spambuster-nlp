import json
import os
import pandas as pd
import requests
import streamlit as st
from src.inference import SpamPredictor

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="SpamBuster - Deteksi SMS Spam IndoBERT", layout="wide")


@st.cache_resource
def load_local_predictor():
    return SpamPredictor()


def predict_via_api_or_local(text):
    try:
        resp = requests.post(API_URL, json={"text": text}, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            data["source"] = "FastAPI REST API"
            return data
    except requests.exceptions.RequestException:
        pass
    predictor = load_local_predictor()
    data = predictor.predict(text)
    data["source"] = "Local IndoBERT Engine"
    return data


st.title("SpamBuster: Deteksi SMS Spam Bahasa Indonesia")
st.caption("Prototipe Produk NLP berbasis Fine-Tuned IndoBERT, FastAPI, dan Wordcloud EDA")

tab1, tab2, tab3 = st.tabs(["Deteksi Real-Time", "Wordcloud & Trending Topic", "Evaluasi Model"])

with tab1:
    sms_input = st.text_area(
        "Masukkan teks SMS untuk diuji:",
        height=140,
        placeholder="Contoh: Selamat nomor anda menang hadiah 50jt hubungi WA 0812xxxx atau klik bit.ly/hadiah",
    )

    if st.button("Analisis Pesan", type="primary"):
        if not sms_input.strip():
            st.warning("Masukkan teks SMS terlebih dahulu.")
        else:
            result = predict_via_api_or_local(sms_input)
            if result["label"] == "SPAM":
                st.error(f"TERDETEKSI SPAM ({result['confidence']}%)")
            else:
                st.success(f"PESAN NORMAL / HAM ({result['confidence']}%)")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Probabilitas Spam", f"{result['prob_spam']}%")
            c2.metric("Probabilitas Ham", f"{result['prob_ham']}%")
            c3.metric("Latensi Inferensi", f"{result['latency_ms']} ms")
            c4.metric("Engine", result["source"])

            with st.expander("Lihat Hasil Prapemrosesan Teks"):
                st.code(result["cleaned_text"])

with tab2:
    eda_path = "outputs/eda_summary.json"
    if os.path.exists(eda_path):
        with open(eda_path, "r", encoding="utf-8") as f:
            eda = json.load(f)

        stats = eda["dataset_stats"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Dataset Bersih", stats["total_samples"])
        m2.metric("SMS Spam", f"{stats['spam_count']} ({stats['spam_pct']}%)")
        m3.metric("SMS Ham", f"{stats['ham_count']} ({stats['ham_pct']}%)")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Wordcloud SMS Spam")
            if os.path.exists("outputs/wordcloud_spam.png"):
                st.image("outputs/wordcloud_spam.png", use_container_width=True)
            st.dataframe(pd.DataFrame(eda["top_keywords"]["spam"]), use_container_width=True)

        with col2:
            st.subheader("Wordcloud SMS Ham")
            if os.path.exists("outputs/wordcloud_ham.png"):
                st.image("outputs/wordcloud_ham.png", use_container_width=True)
            st.dataframe(pd.DataFrame(eda["top_keywords"]["ham"]), use_container_width=True)
    else:
        st.info("Jalankan `python -m src.eda_wordcloud` terlebih dahulu untuk menghasilkan Wordcloud asli.")

with tab3:
    rows = []
    if os.path.exists("outputs/baseline_metrics.json"):
        with open("outputs/baseline_metrics.json", "r", encoding="utf-8") as f:
            rows.extend(json.load(f))
    if os.path.exists("outputs/indobert_metrics.json"):
        with open("outputs/indobert_metrics.json", "r", encoding="utf-8") as f:
            indo = json.load(f)
            rows.append({
                "model": indo["model"],
                "accuracy": indo["accuracy"],
                "precision": indo["precision"],
                "recall": indo["recall"],
                "f1_score": indo["f1_score"],
                "test_samples": indo["test_samples"],
            })

    if rows:
        df_metrics = pd.DataFrame(rows)
        st.dataframe(df_metrics, use_container_width=True)
        st.bar_chart(df_metrics.set_index("model")[["accuracy", "f1_score"]])
    else:
        st.info("Jalankan script pelatihan model baseline dan IndoBERT terlebih dahulu.")