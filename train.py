import json
import pickle
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download("punkt")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()

# ---------- TEXT CLEANING ----------
def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

# ---------- LOAD DATA ----------
with open("career_intents.json") as file:
    data = json.load(file)

patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(preprocess(pattern))
        tags.append(intent["tag"])

# ---------- VECTORIZE ----------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

# ---------- TRAIN MODEL ----------
model = LogisticRegression(max_iter=2000)
model.fit(X, tags)

# ---------- SAVE ----------
pickle.dump(model, open("chatbot_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model Trained Successfully")