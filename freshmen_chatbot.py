import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from datetime import datetime

class FreshmenAssistantChatbot:
    def __init__(self):
        # Load SpaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("✅ SpaCy model loaded successfully.")
        except OSError:
            print("⚠️ Please install the SpaCy model using:")
            print("   python -m spacy download en_core_web_sm")
            self.nlp = None
            return

        # --- Dataset for Freshmen (Taglish-English Hybrid)
        self.qa_dataset = [
            {
                "question": "Paano mag-enroll? Ano ang enrollment process?",
                "answer": "📝 Enrollment Process:\n1️⃣ Online Registration sa school portal\n2️⃣ Submit documents (Form 138, Birth Certificate, ID pictures)\n3️⃣ Tuition assessment\n4️⃣ Payment sa cashier or online\n5️⃣ Get your schedule\n6️⃣ Attend orientation",
                "category": "enrollment"
            },
            {
                "question": "Ano ang requirements para sa enrollment?",
                "answer": "📋 Enrollment Requirements:\n- Form 138 (Report Card)\n- Birth Certificate\n- Good Moral Certificate\n- 2x2 ID Pictures (4 pcs)\n- Medical Certificate\n- Barangay Clearance",
                "category": "enrollment"
            },
            {
                "question": "Magkano ang tuition fee?",
                "answer": "💰 Tuition Fee (approx): ₱30,000–₱50,000 per semester depende sa course. May available installment plan at scholarships.",
                "category": "enrollment"
            },
            {
                "question": "Meron bang scholarship? Paano mag-apply?",
                "answer": "🎓 Available Scholarships:\n• Academic (for honor students)\n• Sports Scholarship\n• CHED, DOST, or LGU grants\nRequirements: Submit grades, application form, and recommendation letter sa Scholarship Office.",
                "category": "scholarship"
            },
            {
                "question": "Kailan start ng classes?",
                "answer": "📅 Classes start usually 1st week of June (1st sem) and November (2nd sem). Orientation is one week before classes.",
                "category": "academic"
            },
            {
                "question": "Ano ang grading system?",
                "answer": "📊 SLSU uses the 1.00–5.00 grading scale.\n1.00 = Excellent, 3.00 = Passing, 5.00 = Failed.\nINC = Incomplete, DRP = Dropped.",
                "category": "academic"
            },
            {
                "question": "Nasaan ang library?",
                "answer": "📚 Library is located on the 3rd floor of the main building. Open from 8 AM – 7 PM (Mon–Fri). Bring your ID.",
                "category": "facilities"
            },
            {
                "question": "Ano ang uniform policy?",
                "answer": "👕 Uniform Policy:\nMon–Thu: Prescribed uniform\nFri: College shirt\nPE days: PE uniform\nStrictly no entry without ID.",
                "category": "policy"
            },
            {
                "question": "May student organizations ba?",
                "answer": "🎉 Yes! Join orgs like Supreme Student Government, IT Society, or Arts Club. Recruitment happens during 1st month of classes.",
                "category": "student_life"
            },
            {
                "question": "Paano pumasa sa subjects?",
                "answer": "📖 Study Tips:\n- Attend classes\n- Review daily\n- Submit all requirements\n- Join study groups\n- Don’t cram! Kaya mo ’yan 💪",
                "category": "tips"
            },
        ]

        # Prepare data for NLP
        self.questions = [qa["question"] for qa in self.qa_dataset]
        self.answers = [qa["answer"] for qa in self.qa_dataset]
        self.categories = [qa["category"] for qa in self.qa_dataset]

        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.questions)

        self.conversation_history = []
        self.student_needs = {cat: 0 for cat in ["enrollment", "academic", "facilities", "student_life", "policy", "scholarship", "tips"]}

    def preprocess(self, text):
        doc = self.nlp(text.lower())
        tokens = [t.lemma_ for t in doc if not t.is_stop and not t.is_punct]
        return " ".join(tokens)

    def find_answer(self, question):
        processed = self.preprocess(question)
        user_vec = self.vectorizer.transform([processed])
        sims = cosine_similarity(user_vec, self.question_vectors)[0]
        idx = np.argmax(sims)
        return self.answers[idx], sims[idx], self.categories[idx]

    def assess(self, category):
        if category in self.student_needs:
            self.student_needs[category] += 1

    def summary(self):
        total = sum(self.student_needs.values())
        if total == 0:
            return "No questions asked yet."
        print("\n📊 STUDENT NEEDS SUMMARY 📊")
        for cat, count in self.student_needs.items():
            if count > 0:
                print(f"• {cat.upper()}: {count} questions")
        print("Keep it up! You’re learning more each time. 🎓")

    def chat(self):
        print("\n" + "="*60)
        print("🎓 WELCOME TO FRESHMEN STUDENT CHATBOT 🎓")
        print("="*60)
        print("Hi! 👋 Ask me about enrollment, grades, policies, orgs, etc.")
        print("Type 'help' to see sample questions, 'summary' for report, 'exit' to quit.\n")

        while True:
            user = input("You: ").strip()
            if user.lower() in ["exit", "quit", "bye"]:
                print("\n👋 Goodbye! Study well and enjoy college life! 🎓")
                self.summary()
                break
            elif user.lower() == "help":
                print("\n📘 Sample questions:")
                print("• Paano mag-enroll?")
                print("• Magkano tuition fee?")
                print("• Nasaan library?")
                print("• Ano grading system?")
                print("• May orgs ba?")
                continue
            elif user.lower() == "summary":
                self.summary()
                continue

            answer, conf, cat = self.find_answer(user)
            self.assess(cat)
            print(f"\n🤖 Chatbot: {answer}")
            print(f"(Confidence: {conf:.2%} | Category: {cat})\n")

if __name__ == "__main__":
    chatbot = FreshmenAssistantChatbot()
    chatbot.chat()
