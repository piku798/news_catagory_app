import streamlit as st
import pickle

# -----------------------------
# Load Model and Vectorizer
# -----------------------------
@st.cache_resource
def load_model():
    with open('nb_model_bow.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('bow_vectorizer.pkl', 'rb') as vec_file:
        vectorizer = pickle.load(vec_file)
    return model, vectorizer

model, vectorizer = load_model()

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="📰 News Category Classifier",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Dark Mode Toggle
# -----------------------------
dark_mode = st.sidebar.checkbox("🌙 Dark mode")

# -----------------------------
# CSS Styling
# -----------------------------
if dark_mode:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

    body {
        background: linear-gradient(135deg, #1f1c2c, #928dab);
        color: #f5f5f5;
        font-family: 'Poppins', sans-serif;
    }

    .main {
        background-color: rgba(40,40,40,0.9);
        border-radius: 15px;
        padding: 30px;
        max-width: 800px;
        margin: auto;
        box-shadow: 0px 0px 20px rgba(0,0,0,0.5);
    }

    .stButton>button {
        width: 100%;
        border-radius: 10px;
        background: #6c5ce7;
        color: white;
        font-size: 18px;
        font-weight: 600;
        padding: 12px 0;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background: #4834d4;
        transform: scale(1.02);
    }

    .stSuccess {
        background-color: #2ecc71 !important;
        color: white !important;
        border-radius: 10px !important;
        padding: 12px !important;
        font-weight: 600;
    }

    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

    body {
        background: linear-gradient(135deg, #89f7fe, #66a6ff);
        font-family: 'Poppins', sans-serif;
        color: #222;
    }

    .main {
        background-color: rgba(255,255,255,0.95);
        border-radius: 15px;
        padding: 30px;
        max-width: 800px;
        margin: auto;
        box-shadow: 0px 0px 20px rgba(0,0,0,0.1);
    }

    .stButton>button {
        width: 100%;
        border-radius: 10px;
        background: #3498db;
        color: white;
        font-size: 18px;
        font-weight: 600;
        padding: 12px 0;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background: #2c80b4;
        transform: scale(1.02);
    }

    .stSuccess {
        background-color: #2ecc71 !important;
        color: white !important;
        border-radius: 10px !important;
        padding: 12px !important;
        font-weight: 600;
    }

    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

# -----------------------------
# Page Title
# -----------------------------
st.markdown("<h1 style='text-align:center;'>🧠 News Category Prediction</h1>", unsafe_allow_html=True)
st.markdown("""
<h3 style='text-align:center;color:#6c5ce7;font-weight:600;'>
Classify any news headline or article into one of the following categories:<br>
Politics | Tech | Business | Entertainment | Sport
</h3>
""", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------
# Input Section
# -----------------------------
st.markdown("<div class='main'>", unsafe_allow_html=True)
user_input = st.text_area("🗞️ Paste your news article or headline:", height=180)

# -----------------------------
# Predict Button
# -----------------------------
if st.button("🔍 Predict Category"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text before predicting.")
    else:
        X_new = vectorizer.transform([user_input])
        prediction = model.predict(X_new)[0]
        st.success(f"🧩 **Predicted Category:** {prediction.capitalize()}")

st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown("""
<hr style="border:1px solid #e3e3e3;">
<div style='text-align:center;font-size:14px;color:gray;'>
📘 Developed by <b>Neelachala Nayak</b> | Powered by <b>Streamlit & NLP</b>
</div>
""", unsafe_allow_html=True)
