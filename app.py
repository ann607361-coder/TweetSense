import json
import pickle
import re
from pathlib import Path

import numpy as np
import streamlit as st
import nltk
import emoji
import contractions

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer


BASE = Path(__file__).parent
MODELS = BASE / "saved_models"

st.set_page_config(
    page_title="تحليل مشاعر تغريدات كوفيد-19",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #101827;
    color: #F1F5F9;
    direction: rtl;
    font-family: 'Cairo', sans-serif;
}

html, body, [class*="css"], button, input, textarea {
    font-family: 'Cairo', sans-serif !important;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    background: linear-gradient(135deg, #182B49, #243B64);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #344B70;
    margin-bottom: 25px;
    text-align: center;
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
}

.hero p {
    color: #C4D2E8;
    font-size: 16px;
}

.section-title {
    color: #E2E8F0;
    font-size: 20px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 12px;
    text-align: right;
}

.info-card {
    background: #1B2940;
    border: 1px solid #344B70;
    border-radius: 14px;
    padding: 20px;
    min-height: 145px;
    text-align: right;
}

.info-card h4 {
    color: #93C5FD;
    font-size: 18px;
}

.info-card p {
    color: #CBD5E1;
    font-size: 14px;
    line-height: 1.8;
}

.stTextArea textarea {
    background-color: #1B2940 !important;
    color: white !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
    direction: ltr !important;
    text-align: left !important;
}

.stTextArea label,
.stSelectbox label {
    color: #CBD5E1 !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #1B2940;
    border-color: #475569;
    color: white;
}

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    border: 1px solid #93C5FD;
    color: white;
}

.result-card {
    background: #1B2940;
    border: 1px solid #344B70;
    border-radius: 16px;
    padding: 25px;
    text-align: center;
    margin-top: 15px;
    min-height: 145px;
}

.result-label {
    color: #94A3B8;
    font-size: 15px;
}

.result-value {
    color: #F1F5F9;
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
}

.negative {
    color: #FB7185;
}

.neutral {
    color: #FBBF24;
}

.positive {
    color: #34D399;
}

hr {
    border-color: #334155;
}

[data-testid="stProgress"] {
    direction: ltr;
}

.stAlert {
    direction: rtl;
    text-align: right;
}

.footer {
    text-align: center;
    color: #94A3B8;
    padding: 15px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_nltk_resources():
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet")
    ]

    for resource_path, package in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package, quiet=True)

    stops = set(stopwords.words("english"))
    stops -= {"not", "no", "nor", "never"}

    return (
        stops,
        WordNetLemmatizer(),
        TreebankWordTokenizer()
    )


@st.cache_resource
def load_label_encoder():
    with open(MODELS / "label_encoder.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_keras_files():
    with open(MODELS / "keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open(MODELS / "sequence_config.json", encoding="utf-8") as f:
        config = json.load(f)

    return tokenizer, config


@st.cache_resource
def load_keras_model(name):
    import tensorflow as tf

    return tf.keras.models.load_model(
        MODELS / f"{name}_model.keras"
    )


@st.cache_resource
def load_bert():
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )

    path = MODELS / "bert_sentiment_model"

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


def clean_text(text):
    stops, lemmatizer, word_tokenizer = load_nltk_resources()

    text = str(text).lower()
    text = contractions.fix(text)
    text = emoji.replace_emoji(text, replace=" ")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", "")
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    words = word_tokenizer.tokenize(text)

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stops
    ]

    return " ".join(words)


def predict_keras(text, model_name, encoder):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    tokenizer, config = load_keras_files()
    model = load_keras_model(model_name.lower())

    cleaned_text = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned_text])

    padded = pad_sequences(
        sequence,
        maxlen=config["max_len"],
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(padded, verbose=0)[0]

    if len(probabilities) != len(encoder.classes_):
        raise ValueError("عدد مخرجات النموذج لا يتوافق مع فئات المشاعر.")

    return probabilities


def predict_bert(text, encoder):
    import torch

    tokenizer, model, device = load_bert()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0].cpu().numpy()

    if len(probabilities) != len(encoder.classes_):
        raise ValueError("عدد مخرجات النموذج لا يتوافق مع فئات المشاعر.")

    return probabilities


labels_ar = {
    "Negative": "سلبي",
    "Neutral": "محايد",
    "Positive": "إيجابي"
}

sentiment_styles = {
    "Negative": ("negative", "😟"),
    "Neutral": ("neutral", "😐"),
    "Positive": ("positive", "😊")
}


st.markdown("""
<div class="hero">
    <h1>📊 تحليل مشاعر تغريدات كوفيد-19</h1>
    <p>
        اكتشف المشاعر التي يعبر عنها النص باستخدام نماذج
        التعلم العميق والذكاء الاصطناعي.
    </p>
</div>
""", unsafe_allow_html=True)


st.markdown(
    '<div class="section-title">🧠 نماذج تحليل المشاعر</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h4>🧠 LSTM</h4>
        <p>يحلل تسلسل الكلمات والعلاقات بينها لفهم أنماط المشاعر في النص.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h4>🔄 RNN</h4>
        <p>يعالج الكلمات بالتتابع للتعرف على الأنماط المرتبطة بالمشاعر.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h4>🤖 DistilBERT</h4>
        <p>يستخدم بنية المحولات لفهم سياق الكلمات والعلاقات بينها.</p>
    </div>
    """, unsafe_allow_html=True)


st.markdown(
    '<div class="section-title">✍️ أدخل النص المراد تحليله</div>',
    unsafe_allow_html=True
)

text = st.text_area(
    "النص",
    height=150,
    placeholder="اكتب التغريدة أو النص باللغة الإنجليزية هنا...",
    label_visibility="collapsed"
)

st.markdown(
    '<div class="section-title">اختر نموذج التحليل</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([2, 1])

with col1:
    model_choice = st.selectbox(
        "النموذج",
        ["DistilBERT", "LSTM", "RNN"],
        label_visibility="collapsed"
    )

with col2:
    predict_button = st.button(
        "🔍 تحليل المشاعر",
        use_container_width=True
    )


if predict_button:

    if not text.strip():
        st.warning("يرجى إدخال نص قبل بدء التحليل.")

    else:
        try:
            with st.spinner("جارٍ تحليل النص، يرجى الانتظار..."):

                encoder = load_label_encoder()
  

                if model_choice in ["LSTM", "RNN"]:
                    probabilities = predict_keras(
                        text,
                        model_choice,
                        encoder
                    )
                else:
                    probabilities = predict_bert(
                        text,
                        encoder
                    )

                predicted_index = int(np.argmax(probabilities))

                predicted_label = str(
                    encoder.inverse_transform([predicted_index])[0]
                )

                confidence = float(probabilities[predicted_index])

            color_class, icon = sentiment_styles.get(
                predicted_label,
                ("neutral", "📊")
            )

            arabic_label = labels_ar.get(
                predicted_label,
                predicted_label
            )

            st.markdown("---")

            st.markdown(
                '<div class="section-title">📋 نتيجة التحليل</div>',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">المشاعر المتوقعة</div>
                    <div class="result-value {color_class}">
                        {icon} {arabic_label}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">نسبة الثقة</div>
                    <div class="result-value">
                        {confidence * 100:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(
                '<div class="section-title">📈 احتمالات المشاعر</div>',
                unsafe_allow_html=True
            )

            for label, probability in zip(
                encoder.classes_,
                probabilities
            ):
                label = str(label)
                arabic_name = labels_ar.get(label, label)
                percentage = float(probability)

                st.write(
                    f"**{arabic_name} — {percentage * 100:.2f}%**"
                )

                st.progress(percentage)

            st.caption(f"النموذج المستخدم: {model_choice}")

            st.success("اكتمل تحليل النص بنجاح.")

        except FileNotFoundError as error:
            st.error(
                f"ملف النموذج غير موجود: {error.filename or str(error)}"
            )

        except LookupError as error:
            st.error(f"مورد NLTK غير متوفر: {error}")

        except Exception as error:
            st.error(
                f"حدث خطأ أثناء التحليل: {type(error).__name__}: {error}"
            )


st.markdown("---")

st.markdown("""
<div class="footer">
    مشروع تحليل مشاعر تغريدات كوفيد-19
    <br>
    LSTM • RNN • DistilBERT
</div>
""", unsafe_allow_html=True)