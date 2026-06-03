import streamlit as st
import pickle
import PyPDF2
import pandas as pd

# -----------------------------------
# Page Configuration
# -----------------------------------
st.set_page_config(
    page_title="AI Resume Classifier",
    page_icon="🚀",
    layout="wide"
)

# -----------------------------------
# Load Model
# -----------------------------------
with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("resume_classifier.pkl", "rb") as f:
    model = pickle.load(f)

# -----------------------------------
# Custom CSS
# -----------------------------------
st.markdown("""
<style>

/* Main Background */
.stApp {
   background: linear-gradient(
    135deg,
    #020617,
    #0F172A,
    #1E293B
);
    color: white;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111827;
}

/* Metric Cards */
[data-testid="metric-container"] {
    background: #111827;
    border: 1px solid #475569;
    border-radius: 15px;
    padding: 20px;
}

/* Text Area */
textarea {
    background-color: #1E293B !important;
    color: white !important;
    border-radius: 12px !important;
}

/* Button */
.stButton > button {
    width: 100%;
    height: 55px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(
        90deg,
        #6366F1,
        #8B5CF6
    );
    color: white;
    font-size: 18px;
    font-weight: bold;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    padding-top: 20px;
}

/* Upload Section */
[data-testid="stFileUploader"] {
    background-color: #1E293B;
    border-radius: 12px;
    padding: 10px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 15px;
}

            [data-testid="stSidebar"] * {
    color: white !important;
}
            
        [data-testid="stFileUploader"] {
    background-color: #111827;
    border: 2px dashed #6366F1;
    border-radius: 15px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# Sidebar
# -----------------------------------
with st.sidebar:

    st.title("📊 Project Information")

    st.markdown("---")

    st.markdown("""
### Model Details

- Logistic Regression
- TF-IDF Features
- 24 Categories
- 2484 Resumes
- Accuracy: 64.6%
""")

    st.markdown("---")

    st.markdown("""
### Tech Stack

- Python
- NLP
- Pandas
- Scikit-Learn
- Streamlit
""")

    st.markdown("---")

    st.markdown("""
### Workflow

Resume → TF-IDF

TF-IDF → Logistic Regression

Model → Category Prediction
""")

# -----------------------------------
# Hero Section
# -----------------------------------
st.markdown("""
<div style='text-align:center;'>

<h1 style='font-size:60px;color:white;'>
🚀 AI Resume Classification System
</h1>

<p style='font-size:22px;color:#CBD5E1;'>
Built by Rohith Sri Varma
</p>

<p style='font-size:18px;color:#94A3B8;'>
AI-Powered Resume Screening & Career Classification
</p>

</div>
""", unsafe_allow_html=True)

# -----------------------------------
# Statistics Cards
# -----------------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Dataset", "2484")

with col2:
    st.metric("Categories", "24")

with col3:
    st.metric("Accuracy", "64.6%")

with col4:
    st.metric("Model", "LogReg")

st.markdown("---")

# -----------------------------------
# File Upload
# -----------------------------------
uploaded_file = st.file_uploader(
    "📄 Upload Resume",
    type=["pdf", "txt"]
)

resume_text = ""

if uploaded_file is not None:

    if uploaded_file.type == "application/pdf":

        pdf_reader = PyPDF2.PdfReader(uploaded_file)

        for page in pdf_reader.pages:

            text = page.extract_text()

            if text:
                resume_text += text

        st.success("✅ PDF uploaded successfully")

    elif uploaded_file.type == "text/plain":

        resume_text = uploaded_file.read().decode("utf-8")

        st.success("✅ TXT file uploaded successfully")

# -----------------------------------
# Resume Text Area
# -----------------------------------
resume_text = st.text_area(
    "Resume Content",
    value=resume_text,
    height=300
)

# -----------------------------------
# Prediction
# -----------------------------------
if st.button("🚀 Predict Category"):

    if resume_text.strip():

        resume_vector = tfidf.transform([resume_text])

        prediction = model.predict(resume_vector)

        probabilities = model.predict_proba(
            resume_vector
        )[0]

        confidence = max(probabilities) * 100

        # -----------------------------
        # Prediction Card
        # -----------------------------
        st.markdown(
        f"""
        <div style="
        background:#1E293B;
        padding:25px;
        border-radius:15px;
        border-left:6px solid #6366F1;
        margin-top:20px;
        ">

        <h2 style="color:white;">
        🎯 {prediction[0]}
        </h2>

        <p style="color:#CBD5E1;">
        Predicted Career Category
        </p>

        </div>
        """,
        unsafe_allow_html=True
        )

        # -----------------------------
        # Confidence
        # -----------------------------
        st.markdown("### 📈 Confidence Score")

        st.progress(confidence / 100)

        st.info(
            f"Confidence Score: {confidence:.2f}%"
        )

        # -----------------------------
        # Top 3 Predictions
        # -----------------------------
        st.markdown("### 🏆 Top 3 Predictions")

        classes = model.classes_

        top_indices = probabilities.argsort()[-3:][::-1]

        top_data = []

        for idx in top_indices:

            top_data.append({
                "Category": classes[idx],
                "Probability (%)":
                    round(probabilities[idx] * 100, 2)
            })

        top_df = pd.DataFrame(top_data)

        st.dataframe(
            top_df,
            use_container_width=True
        )

    else:

        st.warning(
            "⚠️ Please upload or paste a resume."
        )

# -----------------------------------
# Footer
# -----------------------------------
st.markdown("---")

st.markdown("""
<div class='footer'>

Built with  Python, NLP,
TF-IDF, Logistic Regression and Streamlit

</div>
""", unsafe_allow_html=True)