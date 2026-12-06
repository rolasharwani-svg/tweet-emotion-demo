"""
CCDS 670 - Interactive In-Class Live Demo Application
Emotion Detection in Tweets: Comparing Classical NLP Classifiers with a Sentiment Lexicon
Dataset: Hugging Face `dair-ai/emotion` (CARER Twitter Emotion Dataset)
Run with: streamlit run streamlit_demo_app.py
"""
from pdb import run


# Install dependencies with: pip install streamlit pandas numpy scikit-learn lime datasets
class interactive_streamlit_tweet_emotion_demo_app:
    ...

# Run with: streamlit run interactive_streamlit_tweet_emotion_demo_app.py

import streamlit as st
import numpy as np
from emotion_detection_pipeline import (
    TweetPreprocessor,
    EmotionLexiconAnalyzer,
    load_dair_emotion_splits,
    EMOTION_LABELS,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from lime.lime_text import LimeTextExplainer

st.set_page_config(
    page_title="CCDS 670 | Tweet Emotion Detection (dair-ai/emotion)",
    layout="wide",
)

st.title("Tweet Emotion Detection: Classical NLP vs. Sentiment Lexicon")
st.caption(
    "CCDS 670 Course Project — Trained on Hugging Face `dair-ai/emotion` (20,000 tweets across 6 emotions: sadness, joy, love, anger, fear, surprise)"
)


@st.cache_resource
def load_emotion_engine():
    train_df, _ = load_dair_emotion_splits("split")

    prep = TweetPreprocessor()
    lex = EmotionLexiconAnalyzer()
    train_df["clean"] = train_df["text"].apply(prep.clean_tweet)

    pipe = make_pipeline(
        TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, C=2.0),
    )
    pipe.fit(train_df["clean"], train_df["emotion"])
    explainer = LimeTextExplainer(class_names=list(pipe.classes_))
    return prep, lex, pipe, explainer


prep, lex, pipe, explainer = load_emotion_engine()

tweet_input = st.text_area(
    "Enter a tweet to compare Lexicon vs. Classical ML emotion classification:",
    value="im feeling so anxious and terrified about failing my presentation tomorrow",
    height=110,
)

if st.button("Compare Lexicon vs. Classical ML Classifier", type="primary"):
    cleaned = prep.clean_tweet(tweet_input)

    # 1. Sentiment Lexicon Output
    lex_scores = lex.score_lexicon(cleaned)
    lex_best = max(lex_scores.items(), key=lambda x: x[1])
    lex_pred = lex_best[0] if lex_best[1] > 0 else "joy (majority prior fallback)"

    # 2. Classical ML Output
    probs = pipe.predict_proba([cleaned])[0]
    classes = list(pipe.classes_)
    pred_idx = int(np.argmax(probs))
    ml_pred = classes[pred_idx]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Sentiment Lexicon Output (Rule-Based)")
        st.info(f"Lexicon Predicted Emotion: **{lex_pred.upper()}**")
        lex_df = [
            {
                "Emotion Label": e.capitalize(),
                "Normalized Lexicon Score": round(lex_scores[e], 4),
            }
            for e in EMOTION_LABELS
        ]
        st.dataframe(lex_df, use_container_width=True)

    with col2:
        st.subheader("2. Classical ML Output (TF-IDF + Logistic Regression)")
        st.success(f"ML Predicted Emotion: **{ml_pred.upper()}** ({probs[pred_idx]:.1%} confidence)")
        ml_df = sorted(
            [
                {
                    "Emotion Label": c.capitalize(),
                    "Predicted Probability (%)": round(float(p) * 100, 2),
                }
                for c, p in zip(classes, probs)
            ],
            key=lambda row: row["Predicted Probability (%)"],
            reverse=True,
        )
        st.dataframe(ml_df, use_container_width=True)

    st.subheader("3. LIME Token-Level Attribution (Explainable NLP)")
    exp = explainer.explain_instance(cleaned, pipe.predict_proba, num_features=6, top_labels=1)
    exp_df = [
        {"Token / N-Gram": token, "Contribution Weight": weight}
        for token, weight in exp.as_list(label=pred_idx)
    ]
    st.dataframe(exp_df, use_container_width=True)