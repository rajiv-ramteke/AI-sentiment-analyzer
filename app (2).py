
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(page_title="AI Sentiment App", page_icon="🧠", layout="centered")

st.markdown("<h1 style='text-align:center;color:#4CAF50;'>🧠 AI Sentiment Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;'>Positive 😊 or Negative 😡 Text Detection</h4>", unsafe_allow_html=True)

st.markdown("---")

# Dataset
data = {
    'text': [
        "I love this movie",
        "This is amazing",
        "I hate this",
        "Worst experience ever",
        "I really enjoyed it",
        "Not good at all",
        "Very nice product",
        "I will never buy this",
        "Absolutely fantastic",
        "This is very bad"
    ],
    'label': [
        "positive","positive","negative","negative",
        "positive","negative","positive","negative",
        "positive","negative"
    ]
}

df = pd.DataFrame(data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

model = MultinomialNB()
model.fit(X, y)

# Input
user_input = st.text_area("✍️ Enter your text")

if st.button("🔍 Analyze"):

    if user_input.strip() == "":
        st.warning("Please enter text!")

    else:
        vec = vectorizer.transform([user_input])
        prediction = model.predict(vec)[0]
        confidence = model.predict_proba(vec).max()

        st.markdown("---")
        st.subheader("📊 Result")

        if prediction == "positive":
            st.markdown("<h3 style='color:green;'>😊 Positive Sentiment</h3>", unsafe_allow_html=True)
        else:
            st.markdown("<h3 style='color:red;'>😡 Negative Sentiment</h3>", unsafe_allow_html=True)

        st.progress(float(confidence))
        st.metric("Confidence", f"{confidence*100:.2f}%")

        st.success("AI model analyzed text using Naive Bayes NLP")
