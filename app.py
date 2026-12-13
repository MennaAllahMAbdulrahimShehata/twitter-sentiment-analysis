"""Streamlit demo:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src.data import clean_text
from src.train import train

TEXT = {
    "English": {
        "title": "Abusive tweet detector",
        "warning": "Educational project. It only reads English and it makes mistakes.",
        "input": "Write an English tweet",
        "button": "Check",
        "flag": "The model flags this tweet as racist or sexist.",
        "ok": "The model does not flag this tweet.",
        "empty": "Write some English words first.",
        "quality": "How good is the model on unseen tweets?",
    },
    "العربية": {
        "title": "كاشف التغريدات المسيئة",
        "warning": "مشروع تعليمي. يفهم الإنجليزية فقط، ويخطئ أحيانًا.",
        "input": "اكتب تغريدة بالإنجليزية",
        "button": "افحص",
        "flag": "الموديل يصنف هذه التغريدة على أنها عنصرية أو متحيزة جنسيًا.",
        "ok": "الموديل لا يصنف هذه التغريدة على أنها مسيئة.",
        "empty": "اكتب كلمات إنجليزية أولًا.",
        "quality": "ما مدى جودة الموديل على تغريدات لم يرها؟",
    },
}


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train()


st.set_page_config(page_title="Abusive tweet detector", page_icon="💬")
lang = st.sidebar.radio("Language / اللغة", list(TEXT))
t = TEXT[lang]
if lang == "العربية":
    st.markdown("<style>.stMain{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)

model, report = get_model()
st.title(t["title"])
st.warning(t["warning"])

with st.form("tweet"):
    tweet = st.text_area(t["input"], "What a lovely day with my friends", max_chars=280)
    submitted = st.form_submit_button(t["button"])

if submitted:
    text = clean_text(tweet)
    if not text:
        st.info(t["empty"])
    elif model.predict([text])[0]:
        st.error(t["flag"])
    else:
        st.success(t["ok"])

with st.expander(t["quality"]):
    st.write(report["best_model"])
    st.table(pd.DataFrame(report["test"], index=["test"]).T.round(3))
