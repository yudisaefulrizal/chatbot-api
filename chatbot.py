# save as: chatbot_api.py
# PRODUCTION-READY | SINGLE FOLDER | NO FLASK-CORS

import nltk
import numpy as np
import string
import warnings
import json
import os

from flask import Flask, request, jsonify
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')

# ==========================================
# 0. BASE DIRECTORY (WAJIB UNTUK VPS)
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data_pesantren.json')

# ==========================================
# 1. INIT FLASK APP
# ==========================================
app = Flask(__name__)

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,POST,PUT,DELETE,OPTIONS')
    return response

@app.route('/chat', methods=['OPTIONS'])
@app.route('/reload', methods=['OPTIONS'])
def handle_options():
    return '', 200

# ==========================================
# 2. GLOBAL VARIABLES
# ==========================================
data_kalimat = []
vectorizer = None
tfidf_matrix = None
lemmatizer = None

# ==========================================
# 3. LOAD DATA JSON (SAFE PATH)
# ==========================================
def load_data_from_json(file_path=DATA_PATH):
    try:
        if not os.path.exists(file_path):
            print("JSON tidak ditemukan, pakai data default")
            return [
                "Pesantren Al Yusro adalah lembaga pendidikan Islam.",
                "Pesantren Al Yusro memiliki program Tahfidz Al-Quran.",
                "Pesantren Al Yusro berdiri pada tahun 1990."
            ]

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, dict):
            for key in ["sentences", "data", "questions"]:
                if key in data and isinstance(data[key], list):
                    return data[key]

            sentences = []
            for v in data.values():
                if isinstance(v, str):
                    sentences.append(v)
                elif isinstance(v, list):
                    sentences.extend([x for x in v if isinstance(x, str)])
            return sentences

        if isinstance(data, list):
            return data

        return [str(data)]

    except Exception as e:
        print("Gagal load JSON:", e)
        return ["Pesantren Al Yusro adalah lembaga pendidikan Islam."]

# ==========================================
# 4. INITIALIZE MODEL (DIPANGGIL SAAT IMPORT)
# ==========================================
def initialize_model():
    global data_kalimat, vectorizer, tfidf_matrix, lemmatizer

    print("Initializing model...")

    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)

    lemmatizer = WordNetLemmatizer()
    data_kalimat = load_data_from_json()

    def clean_text(text):
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = nltk.word_tokenize(text)
        return " ".join(lemmatizer.lemmatize(t) for t in tokens)

    cleaned = [clean_text(s) for s in data_kalimat]

    vectorizer = TfidfVectorizer(
        tokenizer=nltk.word_tokenize,
        stop_words='english',
        max_features=5000,
        max_df=0.85
    )

    tfidf_matrix = vectorizer.fit_transform(cleaned)

    print(f"Model siap | Kalimat: {len(data_kalimat)} | TF-IDF: {tfidf_matrix.shape}")

# ===============================
# 5. CHAT LOGIC
# ===============================
def get_response(user_input):
    def clean(text):
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return " ".join(lemmatizer.lemmatize(t) for t in nltk.word_tokenize(text))

    cleaned = clean(user_input)
    if not cleaned.strip():
        return {"response": "Pertanyaan tidak valid.", "found": False, "confidence": 0}

    vector = vectorizer.transform([cleaned])
    similarity = cosine_similarity(vector, tfidf_matrix)
    idx = similarity.argmax()
    score = similarity[0][idx]

    if score < 0.05:
        return {
            "response": "Maaf, informasi tidak ditemukan.",
            "confidence": float(score),
            "found": False
        }

    return {
        "response": data_kalimat[idx],
        "confidence": float(score),
        "found": True
    }

# ==========================================
# 6. ROUTES
# ==========================================
@app.route('/')
def home():
    return jsonify({
        "service": "Pesantren Al Yusro Chatbot API",
        "status": "running"
    })

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "question is required"}), 400

    q = data['question'].strip()
    greetings = {
        "assalamualaikum": "Wa'alaikumussalam warahmatullahi wabarakatuh.",
        "halo": "Silakan bertanya seputar Pesantren Al Yusro."
    }

    if q.lower() in greetings:
        return jsonify({"response": greetings[q.lower()], "found": True})

    result = get_response(q)
    result["question"] = q
    return jsonify(result)

@app.route('/health')
def health():
    return jsonify({
        "status": "healthy",
        "sentences": len(data_kalimat),
        "tfidf_shape": tfidf_matrix.shape
    })

@app.route('/reload', methods=['POST'])
def reload_data():
    initialize_model()
    return jsonify({"message": "Model reloaded", "sentences": len(data_kalimat)})

# ==========================================
# 7. INIT MODEL SAAT IMPORT (GUNICORN READY)
# ==========================================
initialize_model()

# ==========================================
# 8. LOCAL RUN
# ==========================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
