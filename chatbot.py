# save as: chatbot_api.py (NO FLASK-CORS VERSION)

import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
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
# 1. INIT FLASK APP dengan CORS manual
# ==========================================
app = Flask(__name__)

# Fungsi untuk handle CORS secara manual
@app.after_request
def after_request(response):
    """Tambahkan headers CORS ke semua response"""
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Handle OPTIONS requests untuk CORS preflight
@app.route('/chat', methods=['OPTIONS'])
@app.route('/reload', methods=['OPTIONS'])
def handle_options():
    """Handle preflight OPTIONS requests"""
    return '', 200

# ==========================================
# 2. GLOBAL VARIABLES
# ==========================================
data_kalimat = []
vectorizer = None
tfidf_matrix = None
lemmatizer = None

# ==========================================
# 3. LOAD & PREPARE DATA
# ==========================================
def load_data_from_json(file_path='data_pesantren.json'):
    """Load and parse JSON data"""
    try:
        if not os.path.exists(file_path):
            print(f"File {file_path} tidak ditemukan, menggunakan data default")
            return [
                "Pesantren Al Yusro adalah lembaga pendidikan Islam.",
                "Pesantren ini didirikan pada tahun 1990.",
                "Lokasi pesantren berada di Jalan Pendidikan No. 1.",
                "Pesantren memiliki program Tahfidz Al-Quran.",
                "Kurikulum pesantren mengintegrasikan ilmu agama dan umum.",
                "Pesantren dipimpin oleh Kyai Haji Ahmad Dahlan.",
                "Program Tahfidz Al-Quran mencakup hafalan 30 juz.",
                "Pesantren menerima siswa dari SD hingga SMA.",
                "Kegiatan pesantren dimulai pukul 05.00 pagi.",
                "Pesantren memiliki fasilitas masjid, perpustakaan, dan asrama."
            ]
            
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            
            if isinstance(data, dict):
                if "sentences" in data:
                    return data["sentences"]
                elif "data" in data:
                    return data["data"]
                elif "questions" in data:
                    return data["questions"]
                else:
                    # Gabungkan semua string values
                    sentences = []
                    for key, value in data.items():
                        if isinstance(value, str):
                            sentences.append(value)
                        elif isinstance(value, list):
                            sentences.extend([str(v) for v in value if isinstance(v, str)])
                    return sentences if sentences else [str(v) for v in data.values()]
            elif isinstance(data, list):
                return data
            else:
                return [str(data)]
                
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        return [
            "Pesantren Al Yusro adalah lembaga pendidikan Islam.",
            "Pesantren ini didirikan pada tahun 1990.",
            "Lokasi pesantren berada di Jalan Pendidikan No. 1."
        ]
    except Exception as e:
        print(f"Gagal memuat data: {e}")
        return [
            "Pesantren Al Yusro adalah lembaga pendidikan Islam.",
            "Pesantren ini didirikan pada tahun 1990.",
            "Lokasi pesantren berada di Jalan Pendidikan No. 1."
        ]

# ==========================================
# 4. INITIALIZE MODEL
# ==========================================
def initialize_model():
    """Initialize NLTK and TF-IDF model"""
    global data_kalimat, vectorizer, tfidf_matrix, lemmatizer
    
    print("Initializing NLTK resources...")
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        print("Downloading NLTK resources...")
        nltk.download('punkt', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        print("NLTK resources downloaded successfully.")
    
    lemmatizer = WordNetLemmatizer()
    
    # Load data
    data_kalimat = load_data_from_json()
    print(f"Loaded {len(data_kalimat)} sentences")
    
    # Tampilkan sample data
    print("Sample data:")
    for i, sentence in enumerate(data_kalimat[:3], 1):
        print(f"  {i}. {sentence[:50]}...")
    
    # Preprocess
    def clean_text(text):
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = nltk.word_tokenize(text)
        tokens = [lemmatizer.lemmatize(word) for word in tokens]
        return " ".join(tokens)
    
    cleaned_sentences = [clean_text(sentence) for sentence in data_kalimat]
    
    # TF-IDF dengan parameter yang lebih robust
    vectorizer = TfidfVectorizer(
        tokenizer=nltk.word_tokenize,
        stop_words='english',
        max_features=5000,
        min_df=1,
        max_df=0.85
    )
    
    tfidf_matrix = vectorizer.fit_transform(cleaned_sentences)
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    print("Model initialized successfully!")

# ==========================================
# 5. RESPONSE FUNCTION
# ==========================================
def get_response(user_input):
    """Get response for user input"""
    global vectorizer, tfidf_matrix, lemmatizer
    
    def clean_text(text):
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = nltk.word_tokenize(text)
        tokens = [lemmatizer.lemmatize(word) for word in tokens]
        return " ".join(tokens)
    
    cleaned_input = clean_text(user_input)
    
    # Cek apakah input kosong setelah cleaning
    if not cleaned_input.strip():
        return {
            "response": "Silakan ajukan pertanyaan yang lebih spesifik tentang pesantren.",
            "confidence": 0.0,
            "found": False
        }
    
    try:
        input_vector = vectorizer.transform([cleaned_input])
        similarity = cosine_similarity(input_vector, tfidf_matrix)
        idx = similarity.argsort()[0][-1]
        score = similarity[0][idx]
        
        # Threshold similarity
        if score < 0.05:
            return {
                "response": "Maaf, informasi tersebut tidak ditemukan dalam data pesantren.",
                "confidence": float(score),
                "found": False,
                "suggestion": "Coba tanyakan tentang sejarah, program, atau lokasi pesantren."
            }
        else:
            return {
                "response": data_kalimat[idx],
                "confidence": float(score),
                "found": True,
                "similarity_score": float(score)
            }
    except Exception as e:
        print(f"Error in get_response: {e}")
        return {
            "response": "Terjadi kesalahan dalam memproses pertanyaan Anda.",
            "confidence": 0.0,
            "found": False,
            "error": str(e)
        }

# ==========================================
# 6. FLASK ROUTES
# ==========================================
@app.route('/')
def home():
    """Home endpoint"""
    return jsonify({
        "message": "Pesantren Al Yusro Chatbot API",
        "version": "1.0",
        "endpoints": {
            "chat": "/chat (POST)",
            "reload": "/reload (POST)",
            "health": "/health (GET)",
            "data_info": "/data_info (GET)",
            "test": "/test (GET)"
        },
        "usage": {
            "chat": "Send POST request with JSON: {'question': 'your question'}",
            "reload": "Reload data from JSON file"
        },
        "cors": "CORS enabled for all origins"
    })

@app.route('/chat', methods=['POST'])
def chat():
    """Chat endpoint"""
    try:
        data = request.get_json()
        
        if not data or 'question' not in data:
            return jsonify({
                "error": "Please provide 'question' in JSON body",
                "example": {"question": "kapan pesantren didirikan?"}
            }), 400
        
        question = data['question'].strip()
        
        if not question:
            return jsonify({
                "error": "Question cannot be empty"
            }), 400
        
        # Greetings dictionary
        greetings = {
            'halo': "Wa'alaikumussalam. Silakan bertanya seputar Pesantren Al Yusro.",
            'hi': "Wa'alaikumussalam. Silakan bertanya seputar Pesantren Al Yusro.",
            'hai': "Wa'alaikumussalam. Silakan bertanya seputar Pesantren Al Yusro.",
            'assalamualaikum': "Wa'alaikumussalam warahmatullahi wabarakatuh. Silakan bertanya!",
            'assalamu\'alaikum': "Wa'alaikumussalam warahmatullahi wabarakatuh. Silakan bertanya!",
            'assalamu alaikum': "Wa'alaikumussalam warahmatullahi wabarakatuh. Silakan bertanya!",
            'salam': "Wa'alaikumussalam. Ada yang bisa saya bantu?",
            'p': "Perkenalkan, saya Asisten Pesantren Al Yusro. Silakan bertanya!",
            'apa kabar': "Alhamdulillah baik. Ada yang bisa saya bantu mengenai pesantren?",
            'perkenalkan': "Perkenalkan, saya Asisten Pesantren Al Yusro. Silakan bertanya!",
            'selamat pagi': "Selamat pagi. Silakan bertanya tentang Pesantren Al Yusro.",
            'selamat siang': "Selamat siang. Ada yang bisa saya bantu?",
            'selamat sore': "Selamat sore. Silakan bertanya seputar pesantren.",
            'selamat malam': "Selamat malam. Saya siap membantu Anda.",
            'terima kasih': "Sama-sama. Semoga bermanfaat!",
            'makasih': "Sama-sama. Jika ada pertanyaan lain, silakan tanyakan!",
            'ok': "Baik. Jika ada pertanyaan lain tentang pesantren, silakan tanyakan.",
            'oke': "Baik. Jika ada pertanyaan lain tentang pesantren, silakan tanyakan."
        }
        
        # Check if it's a greeting
        lower_question = question.lower()
        if lower_question in greetings:
            return jsonify({
                "response": greetings[lower_question],
                "is_greeting": True,
                "confidence": 1.0,
                "found": True,
                "question": question
            })
        
        # Get response from model
        result = get_response(question)
        result["question"] = question
        result["is_greeting"] = False
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "message": "Internal server error",
            "question": question if 'question' in locals() else "Unknown"
        }), 500

@app.route('/reload', methods=['POST'])
def reload_data():
    """Reload data from JSON file"""
    try:
        file_path = request.args.get('file_path', 'data_pesantren.json')
        global data_kalimat, vectorizer, tfidf_matrix
        
        # Load new data
        new_data = load_data_from_json(file_path)
        
        # Re-initialize model
        def clean_text(text):
            text = text.lower()
            text = text.translate(str.maketrans('', '', string.punctuation))
            tokens = nltk.word_tokenize(text)
            tokens = [lemmatizer.lemmatize(word) for word in tokens]
            return " ".join(tokens)
        
        cleaned_sentences = [clean_text(sentence) for sentence in new_data]
        data_kalimat = new_data
        
        # Re-train TF-IDF
        vectorizer = TfidfVectorizer(
            tokenizer=nltk.word_tokenize,
            stop_words='english',
            max_features=5000,
            min_df=1,
            max_df=0.85
        )
        tfidf_matrix = vectorizer.fit_transform(cleaned_sentences)
        
        return jsonify({
            "message": "Data reloaded successfully",
            "sentence_count": len(data_kalimat),
            "file_used": file_path,
            "tfidf_shape": tfidf_matrix.shape
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "message": "Failed to reload data"
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    status = {
        "status": "healthy",
        "model_initialized": vectorizer is not None,
        "data_loaded": len(data_kalimat) > 0,
        "sentence_count": len(data_kalimat),
        "service": "Pesantren Chatbot API",
        "timestamp": np.datetime64('now').astype(str)
    }
    
    if vectorizer is not None and tfidf_matrix is not None:
        status["tfidf_shape"] = f"{tfidf_matrix.shape[0]}x{tfidf_matrix.shape[1]}"
    
    return jsonify(status)

@app.route('/data_info', methods=['GET'])
def data_info():
    """Get information about loaded data"""
    sample_size = min(10, len(data_kalimat))
    return jsonify({
        "total_sentences": len(data_kalimat),
        "sample_sentences": data_kalimat[:sample_size],
        "data_preview": True,
        "word_count": sum(len(sentence.split()) for sentence in data_kalimat[:sample_size])
    })

@app.route('/test', methods=['GET'])
def test_chat():
    """Test endpoint with sample question"""
    test_question = "kapan pesantren didirikan?"
    result = get_response(test_question)
    
    return jsonify({
        "test_question": test_question,
        **result,
        "api_status": "operational",
        "endpoint": "/test"
    })

@app.route('/debug', methods=['GET'])
def debug_info():
    """Debug endpoint untuk melihat kondisi model"""
    vocab_size = len(vectorizer.get_feature_names_out()) if vectorizer else 0
    return jsonify({
        "vectorizer_exists": vectorizer is not None,
        "tfidf_matrix_exists": tfidf_matrix is not None,
        "vocabulary_size": vocab_size,
        "data_sentences": len(data_kalimat),
        "loaded_from": "data_pesantren.json",
        "nltk_resources": ["punkt", "wordnet", "omw-1.4"]
    })

# ==========================================
# 7. ERROR HANDLERS
# ==========================================
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "error": "Endpoint not found",
        "message": "The requested endpoint does not exist",
        "available_endpoints": ["/", "/chat", "/health", "/data_info", "/test", "/reload", "/debug"]
    }), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        "error": "Method not allowed",
        "message": "The HTTP method is not supported for this endpoint"
    }), 405

# ==========================================
# 8. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Initialize model before starting server
    print("=" * 60)
    print("PESANTREN AL YUSRO CHATBOT API")
    print("=" * 60)
    
    # Cek dependencies
    print("Checking dependencies...")
    try:
        import sklearn
        print(f"✓ scikit-learn version: {sklearn.__version__}")
    except ImportError:
        print("✗ scikit-learn not installed. Install with: pip install scikit-learn")
        exit(1)
    
    try:
        import flask
        print(f"✓ Flask version: {flask.__version__}")
    except ImportError:
        print("✗ Flask not installed. Install with: pip install flask")
        exit(1)
    
    initialize_model()
    
    # Start Flask server
    print("\n" + "=" * 60)
    print("SERVER STARTING...")
    print("=" * 60)
    print("\nAPI Endpoints:")
    print("  GET  /           - API documentation")
    print("  POST /chat       - Send question (CORS enabled)")
    print("  POST /reload     - Reload data")
    print("  GET  /health     - Health check")
    print("  GET  /data_info  - Data information")
    print("  GET  /test       - Test endpoint")
    print("  GET  /debug      - Debug information")
    
    print("\nURLs:")
    print(f"  Local:      http://localhost:5000")
    print(f"  Network:    http://127.0.0.1:5000")
    
    print("\nTo use with HTML interface:")
    print("  1. Open 'chatbot.html' in browser")
    print("  2. Make sure API_BASE_URL in HTML is 'http://localhost:5000'")
    
    print("\n" + "=" * 60)
    print("Server is running... (Press Ctrl+C to stop)")
    print("=" * 60)
    
    # Jalankan server
    app.run(
        debug=False, 
        host='0.0.0.0', 
        port=5000
    )