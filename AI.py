# ================= IMPORTS =================
import streamlit as st
import spacy
import random
import numpy as np
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ================= LOAD MODEL =================
nlp = spacy.load("en_core_web_sm")

# ================= LOAD HTML =================
def load_breathing_html():
    with open("bre.htm", "r", encoding="utf-8") as f:
        return f.read()
    
def Smile_catch():
    with open("gm.htm", "r", encoding="utf-8") as f:
        return f.read()

def tic_tac_toe():
    with open("Tic_Tac_Toe_with_AI.htm", "r", encoding="utf-8") as f:
        return f.read()

def bubble():
    with open("bubble.htm", "r", encoding="utf-8") as f:
        return f.read()

# ================= DATASET =================
texts = [

# ================= HAPPY =================
"I feel happy today","I am very happy","I feel joyful","I am excited about life",
"I feel amazing","Life is beautiful","I am enjoying my day","I feel great",
"I love my life","I feel positive","I am smiling","I feel cheerful",
"I feel content","I feel satisfied","I feel lucky","I feel blessed",
"I enjoy spending time with friends","I feel happiest with my family",
"I feel relaxed and happy","I feel confident","I feel proud of myself",
"I am grateful for everything","I feel motivated","I feel energetic",
"I feel wonderful","I feel delighted","I feel fantastic","I feel awesome",

# ================= SAD =================
"I feel sad","I feel very sad","I am depressed","I feel lonely",
"I feel empty","I feel broken inside","I feel hopeless","I feel down",
"I feel like crying","Nothing makes me happy","I feel miserable",
"I feel lost","I feel hurt","I feel tired of everything",
"I feel rejected","I feel abandoned","I feel helpless",
"I feel emotionally drained","I feel low","I feel upset",
"I feel disappointed","I feel weak","I feel ignored","I feel numb",

# ================= STRESSED =================
"I feel stressed","I am stressed with work","Too much pressure in life",
"I feel overwhelmed","I can't handle this pressure",
"I feel anxious","I feel tense","I feel nervous",
"I have too much work","I feel mentally tired",
"I feel exhausted","I feel burned out","I feel worried",
"I feel under pressure","I feel restless","I feel uneasy",
"I feel panic","I feel overloaded","I feel distracted",
"I can't focus properly","I feel confused","I feel drained",

# ================= ANGRY =================
"I am angry","I feel angry","I am frustrated",
"I feel irritated","I am annoyed","I hate everything",
"This makes me mad","I am furious","I am upset with someone",
"I feel rage","I am losing my temper","I feel aggressive",
"I feel triggered","I feel offended","I feel disrespected",
"I feel insulted","I feel bitter","I feel revengeful",
"I feel irritated by people","I feel angry inside","I feel mad at myself",

# ================= HIGH RISK =================
"I want to die","I want to quit my life","No reason to live",
"I feel like ending everything","I want to disappear",
"I don't want to live anymore","Life is meaningless",
"I feel like giving up","I feel no purpose in life",
"I feel like killing myself","I feel done with life",
"I don't see any future","I want everything to end",
"I am tired of living","I feel hopeless about life"
]

labels = (

["happy"] * 28 +
["sad"] * 24 +
["stressed"] * 22 +
["angry"] * 21 +
["sad"] * 15   # high risk mapped to sad
)

# ================= PREPROCESS =================
def preprocess(text):
    doc = nlp(text)
    return " ".join([
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and not token.is_punct
    ])

processed = [preprocess(t) for t in texts]

# ================= MODEL =================
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=7000)
X = vectorizer.fit_transform(processed)

model = LogisticRegression(max_iter=300)
model.fit(X, labels)

# ================= KEYWORD BOOST =================
def keyword_emotion(text):
    text = text.lower()

    if any(w in text for w in [
        "happy","joy","joyful","excited","love",
        "friends","family","good","great","enjoy","fun"
    ]):
        return "happy"

    if any(w in text for w in [
        "sad","depressed","lonely","hopeless","cry","down"
    ]):
        return "sad"

    if any(w in text for w in [
        "stress","pressure","overwhelmed","anxious","tired"
    ]):
        return "stressed"

    if any(w in text for w in [
        "angry","mad","hate","frustrated","annoyed"
    ]):
        return "angry"

    return None

# ================= RISK =================
def detect_risk(text):
    text = text.lower()

    if any(w in text for w in [
        "die","suicide","quit my life","end my life","kill myself"
    ]):
        return "HIGH"

    if any(w in text for w in [
        "nothing matters","tired of life","lost interest"
    ]):
        return "MEDIUM"

    return "LOW"

# ================= RESPONSES =================
jokes = [
    "😂 Why don’t programmers like nature? Too many bugs!",
    "🤣 I told my laptop to relax… it froze!",
    "Success doesn’t come from what you do occasionally, it comes from what you do consistently… unfortunately 😭",
    "Dream big… but also set an alarm, dreams alone won’t do it ⏰",
    
]

motivation = [
    "💙 You are stronger than you think",
    "🌈 Tough times don’t last",
    "✨ Keep going, you got this",
    "I’m not lazy… I’m just on energy-saving mode 🔋.",
    "I told myself I should stop procrastinating… I’ll start tomorrow."
]

# ================= STREAMLIT UI =================
st.set_page_config(page_title="Emotion AI", layout="centered")

st.title("🤖 Emotion AI Assistant")
st.caption("Emotion Detection + Mental Health Support 💙")

user_input = st.text_area("Enter your message:")

if st.button("Analyze"):

    if user_input.strip() == "":
        st.warning("Please enter text")

    else:
        clean = preprocess(user_input)
        vec = vectorizer.transform([clean])

        probs = model.predict_proba(vec)[0]
        model_emotion = model.classes_[np.argmax(probs)]
        confidence = np.max(probs)

        rule = keyword_emotion(user_input)
        emotion = rule if rule else model_emotion

        risk = detect_risk(user_input)

        st.subheader("🧠 Result")

        # ================= HIGH RISK =================
        
        if risk == "HIGH":
            st.error("⚠️ High Risk Detected")
            st.write("💙 Please reach out to someone immediately")
            st.write("📞 Helpline: 1800-599-0019")
            st.write("📱 Text: HOME to 741741")

            st.subheader("🧘 Take a moment to breathe")
            components.html(load_breathing_html(), height=500)

        # ================= MEDIUM RISK =================
        elif risk == "MEDIUM":
            st.warning("⚠️ Medium Risk - Take care")

            st.subheader("🧘 Relax with breathing")
            components.html(load_breathing_html(), height=500)

        # ================= EMOTION =================
        elif emotion == "happy":
            st.success(f"😊 Happy ({confidence:.2f})")
            st.info(random.choice(jokes))
            st.subheader("🧘 Relax with breathing")
            components.html(Smile_catch(), height=600)

        elif emotion == "sad":
            st.warning(f"😢 Sad ({confidence:.2f})")
            st.info(random.choice(motivation))

            st.subheader("🧘 Relax with bubble Game")
            components.html(bubble(), height=500)

        elif emotion == "stressed":
            st.warning(f"😰 Stressed ({confidence:.2f})")
            st.markdown("🧘 Inhale 4s → Hold 4s → Exhale 6s")

            st.subheader("🧘 Relax with tic_tac_toe")
            components.html(tic_tac_toe(), height=540)

        elif emotion == "angry":
            st.warning(f"😡 Angry ({confidence:.2f})")
            st.info("🔥 Pause. Breathe. Respond later.")

            st.subheader("🧘 Calm Down")
            components.html(load_breathing_html(), height=500)