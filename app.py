import streamlit as st
import pickle
import json
import random
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download("punkt")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()

def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

# Load model
model = pickle.load(open("chatbot_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

with open("career_intents.json") as file:
    intents = json.load(file)

# ---------- CHATBOT ----------
def chatbot(text):

    cleaned = preprocess(text)
    X = vectorizer.transform([cleaned])

    probs = model.predict_proba(X)[0]
    confidence = max(probs)
    tag = model.classes_[probs.argmax()]

    print(tag, confidence)

    if confidence < 0.20:
        return "I’m not sure yet. Try asking about careers, resume or interviews."

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

# ---------- UI ----------
st.title("🎯 AI Career Guidance Chatbot")
st.caption("NLP + Machine Learning Career Advisor")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Ask career related question...")

if user_input:
    st.session_state.messages.append({"role":"user","content":user_input})

    response = chatbot(user_input)

    st.session_state.messages.append({"role":"assistant","content":response})

    st.rerun()