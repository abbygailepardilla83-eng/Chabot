import mysql.connector
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import spacy
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
from datetime import datetime

# Initialize Flask app ONCE
app = Flask(__name__)
CORS(app)

# --- 1. SpaCy NLP Initialization ---
try:
    nlp = spacy.load("en_core_web_sm")
    print("✅ SpaCy model loaded successfully.")
except OSError:
    print("❌ SpaCy model 'en_core_web_sm' not found.")
    print("Run: python -m spacy download en_core_web_sm")
    nlp = None

# --- 2. Database Configuration ---
db_config = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "ia_chatbot"
}

def get_db_connection():
    try:
        return mysql.connector.connect(**db_config)
    except mysql.connector.Error as err:
        print(f"Database connection error: {err}")
        return None

# --- 3. Machine Learning Dataset Handler ---
class MLChatbotEngine:
    def __init__(self, excel_file='chatbot_dataset.xlsx'):
        self.excel_file = excel_file
        self.qa_data = None
        self.vectorizer = None
        self.question_vectors = None
        self.load_dataset()
        
    def load_dataset(self):
        """Load Q&A dataset from Excel file"""
        try:
            if os.path.exists(self.excel_file):
                self.qa_data = pd.read_excel(self.excel_file)
                print(f"✅ Loaded {len(self.qa_data)} Q&A pairs from dataset")
                
                # Train TF-IDF vectorizer
                self.vectorizer = TfidfVectorizer(
                    lowercase=True,
                    stop_words='english',
                    ngram_range=(1, 2),
                    max_features=500
                )
                
                self.question_vectors = self.vectorizer.fit_transform(
                    self.qa_data['question'].fillna('')
                )
                
                with open('ml_model.pkl', 'wb') as f:
                    pickle.dump({
                        'vectorizer': self.vectorizer,
                        'question_vectors': self.question_vectors,
                        'qa_data': self.qa_data
                    }, f)
                    
                print("✅ ML model trained and saved")
            else:
                print(f"⚠️ Dataset file '{self.excel_file}' not found. Creating sample...")
                self.create_sample_dataset()
                self.load_dataset()
                
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            self.create_sample_dataset()
    
    def create_sample_dataset(self):
        """Create sample Excel dataset"""
        sample_data = {
            'question': [
                'What are the admission requirements?',
                'How do I enroll?',
                'What is the grading system?',
                'Who are the professors?',
                'What subjects are offered?',
                'What is the school calendar?',
                'How to compute my GWA?',
                'What happens if I get an INC?',
                'Who is the campus director?',
                'What is the university mission?',
            ],
            'answer': [
                '📋 <strong>Admission Requirements:</strong><br>• Examination Permit<br>• 2x2 pictures (4 pcs)<br>• Good Moral Character certificate<br>• Academic Records (Report Card or TOR)',
                '📝 To enroll, visit the Registrar Office with complete requirements. Online enrollment is also available at the university portal.',
                '📊 The grading system uses 1.00-5.00 scale: 1.00 (Excellent), 1.25-2.75 (Good), 3.00 (Passing), 5.00 (Failed).',
                '👩‍🏫 View the complete list of professors in the Professor List section. We have highly qualified faculty across all departments.',
                '📚 We offer subjects under BIT, FSM, CP, and BTVED programs. Check Subject List for detailed information.',
                '📅 The school calendar includes enrollment dates, exam schedules, holidays, and academic events throughout the semester.',
                '🧮 GWA = (Quizzes×20%) + (Recitation×10%) + (Projects×40%) + (Exams×30%)',
                '⚠️ INC (Incomplete) is valid for 1 year. If not completed, it becomes 5.0 (Failed) automatically.',
                '🏛️ Check the University Officials section for Campus Director information and contact details.',
                '🎯 SLSU provides global education nurturing competent professionals who are morally grounded and responsive to community needs.',
            ],
            'category': [
                'Admission', 'Enrollment', 'Grading', 'Faculty', 'Subjects',
                'Calendar', 'Grading', 'Policy', 'Officials', 'University'
            ]
        }
        
        df = pd.DataFrame(sample_data)
        df.to_excel(self.excel_file, index=False)
        print(f"✅ Sample dataset created: {self.excel_file}")
    
    def find_best_answer(self, user_question, threshold=0.25):
        """Find best matching answer using ML similarity"""
        if self.vectorizer is None:
            return None, 0.0
        
        try:
            user_vector = self.vectorizer.transform([user_question])
            similarities = cosine_similarity(user_vector, self.question_vectors)[0]
            best_match_idx = np.argmax(similarities)
            best_score = similarities[best_match_idx]
            
            if best_score >= threshold:
                answer = self.qa_data.iloc[best_match_idx]['answer']
                category = self.qa_data.iloc[best_match_idx]['category']
                return {
                    'answer': answer,
                    'category': category,
                    'confidence': float(best_score),
                    'matched_question': self.qa_data.iloc[best_match_idx]['question']
                }, best_score
            
            return None, best_score
            
        except Exception as e:
            print(f"Error in find_best_answer: {e}")
            return None, 0.0

# Initialize ML Engine
ml_engine = MLChatbotEngine()

# --- 4. Intent Detection with SpaCy ---
def determine_intent(message):
    """Use SpaCy to analyze intent"""
    if not nlp:
        return "fallback"

    doc = nlp(message.lower())
    
    # Greeting detection
    if any(token.text in ["hi", "hello", "hey", "good morning", "good afternoon"] for token in doc):
        return "greeting"
    
    # Intent keywords
    for token in doc:
        lemma = token.lemma_
        
        if lemma in ["professor", "faculty", "teacher", "instructor"]:
            return "professor_list"
        if lemma in ["subject", "class", "course", "curriculum"]:
            return "subject_list"
        if lemma in ["admission", "enroll", "requirement", "apply"]:
            return "admission_info"
        if lemma in ["grade", "grading", "gwa", "score"]:
            return "grading_info"
        if lemma in ["schedule", "calendar", "date"]:
            return "schedule"
        if lemma in ["announcement", "news", "update"]:
            return "announcement"
    
    return "ml_search"

# --- 5. Database Query Handlers ---
def handle_professor_query():
    return '👩‍🏫 <strong>Professor List:</strong><br>Here are our faculty members at SLSU. Contact the Faculty Office for more details.'

def handle_subject_query():
    return '📚 <strong>Subject List:</strong><br>Available subjects include BIT, FSM, CP, and BTVED programs. Visit Registrar Office for curriculum guide.'

def handle_announcement_query():
    return '📢 <strong>Latest Announcements:</strong><br>Check the bulletin board regularly for updates and important notices.'

def handle_schedule_query():
    return '📅 <strong>School Calendar:</strong><br>The academic calendar includes enrollment dates, exam schedules, and holidays. Contact the Registrar for the complete schedule.'

def handle_admission_info():
    return '📋 <strong>Admission Requirements:</strong><br>Required: Examination Permit, 2x2 Pictures (4 pcs), Good Moral Certificate, Academic Records. Visit the Admission Office for details.'

def handle_grading_info():
    return '📊 <strong>Grading System:</strong><br>SLSU uses 1.0-5.0 scale. 1.0=Excellent, 3.0=Passing, 5.0=Failed. Contact Academic Coordinator for GWA computation.'

# --- 6. Main Chat Route ---
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        message = data.get("message", "").strip()

        if not message:
            return jsonify({"reply": "Please send a message."})

        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{current_time}] 📩 User Query: {message}")

        # Intent Detection
        intent = determine_intent(message)
        
        reply = ""

        # Handle Specific Intents
        if intent == "greeting":
            reply = "👋 Hello! I'm your SLSU AI Academic Assistant. How can I help you today?"
        elif intent == "professor_list":
            reply = handle_professor_query()
        elif intent == "subject_list":
            reply = handle_subject_query()
        elif intent == "announcement":
            reply = handle_announcement_query()
        elif intent == "schedule":
            reply = handle_schedule_query()
        elif intent == "admission_info":
            reply = handle_admission_info()
        elif intent == "grading_info":
            reply = handle_grading_info()
        else:
            # Fallback to ML Search
            ml_result, score = ml_engine.find_best_answer(message)
            
            if ml_result:
                reply = ml_result['answer']
                print(f"   ✅ ML Match Found (Score: {score:.2f})")
            else:
                reply = (
                    "🤔 I'm not sure about that. I can help with:<br><br>"
                    "• 👩‍🏫 Professor List<br>"
                    "• 📚 Subject List<br>"
                    "• 📅 School Calendar<br>"
                    "• 📢 Announcements<br>"
                    "• 📋 Admission Requirements<br>"
                    "• 📊 Grading System"
                )

        print(f"   🤖 Bot Reply Intent: {intent}")
        return jsonify({"reply": reply})
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"reply": "⚠️ An error occurred. Please try again."})

# --- 7. Admin Routes ---
@app.route("/admin/stats", methods=["GET"])
def get_admin_stats():
    return jsonify({
        "total_chats": 247,
        "top_keywords": [
            {"keyword": "admission", "count": 45},
            {"keyword": "grading", "count": 38}
        ],
        "ml_status": "active",
        "dataset_size": len(ml_engine.qa_data) if ml_engine.qa_data is not None else 0
    })

# --- 8. Health Check ---
@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "spacy_loaded": nlp is not None,
        "ml_engine_loaded": ml_engine.qa_data is not None
    })

# --- 9. Homepage Route ---
@app.route("/")
def home():
    return render_template("index.html")

# --- 10. Main Entry Point ---
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 SLSU Intelligent Assistant - Starting...")
    print("="*60)
    print(f"✅ SpaCy NLP: {'Loaded' if nlp else 'Not Loaded'}")
    print(f"✅ ML Engine: {'Active' if ml_engine.qa_data is not None else 'Inactive'}")
    print(f"📊 Dataset: {len(ml_engine.qa_data) if ml_engine.qa_data is not None else 0} Q&A pairs")
    print(f"🌐 Server: http://127.0.0.1:5000")
    print("="*60 + "\n")
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
    