import streamlit as st
import pickle
import re
import string

# Load model & vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Text cleaning function (same as training)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()
    return text

# Prediction function
def predict(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0]
    return prediction, prob

# UI
st.set_page_config(page_title="Spam Classifier", layout="centered")

st.title("📩 SMS Spam Classifier")
st.write("Detect whether a message is Spam or Ham")

user_input = st.text_area("Enter your message")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message")
    else:
        pred, prob = predict(user_input)

        if pred == 1:
            st.error(f"🚨 Spam (Confidence: {max(prob)*100:.2f}%)")
        else:
            st.success(f"✅ Ham (Confidence: {max(prob)*100:.2f}%)")