import streamlit as st
import joblib
import pandas as pd
from fpdf import FPDF

# Load the trained model and TF-IDF vectorizer
model = joblib.load('drug_symptom_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')

# Streamlit configuration
st.set_page_config(page_title="Medibot - Smart Drug Advisor", page_icon="💊", layout="centered")

# --- Custom CSS ---
st.markdown("""
    <style>
    body {
        background-color: #f4f6f9;
    }
    .main {
        background-color: #ffffff;
        border-radius: 15px;
        padding: 25px;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    }
    h1 {
        text-align: center;
        color: #2b8a3e;
    }
    .stTextInput > div > div > input {
        border-radius: 8px;
    }
    .stTextArea textarea {
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Title and Header ---
st.title("💊 MediBot: Smart Drug Advisor")
st.markdown("### Your AI-powered assistant for personalized drug recommendations 💡")

# --- User Inputs ---
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Enter Age", min_value=1, max_value=120, step=1)
with col2:
    gender = st.selectbox("Select Gender", ["Male", "Female", "Other"])

bp = st.selectbox("Blood Pressure", ["LOW", "NORMAL", "HIGH"])
chol = st.selectbox("Cholesterol Level", ["LOW", "NORMAL", "HIGH"])
na_to_k = st.number_input("Na_to_K Ratio", min_value=5.0, max_value=50.0, step=0.1)

symptoms_input = st.text_area("Enter Symptoms (comma separated)", placeholder="e.g. fever, headache, nausea")

# --- Prediction ---
if st.button("🔍 Recommend Drug"):
    if symptoms_input.strip():
        # Transform input and predict
        symptoms_vector = tfidf.transform([symptoms_input])
        predicted_drug = model.predict(symptoms_vector)[0]

        # Show result
        st.success(f"💊 **Recommended Drug:** {predicted_drug}")

        # --- Generate PDF Report ---
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Medibot Drug Recommendation Report", ln=True, align='C')
        pdf.ln(10)
        pdf.cell(200, 10, txt=f"Age: {age}, Gender: {gender}", ln=True)
        pdf.cell(200, 10, txt=f"Blood Pressure: {bp}, Cholesterol: {chol}, Na_to_K: {na_to_k}", ln=True)
        pdf.ln(5)
        pdf.multi_cell(0, 10, txt=f"Symptoms: {symptoms_input}")
        pdf.cell(200, 10, txt=f"Recommended Drug: {predicted_drug}", ln=True)
        pdf_output = "patient_report.pdf"
        pdf.output(pdf_output)

        # --- PDF Download Button ---
        with open(pdf_output, "rb") as file:
            st.download_button(
                label="📄 Download Recommendation Report",
                data=file,
                file_name="patient_report.pdf",
                mime="application/octet-stream"
            )

        # --- Save to CSV ---
        new_data = pd.DataFrame([{
            'Age': age,
            'Sex': gender,
            'BP': bp,
            'Cholesterol': chol,
            'Na_to_K': na_to_k,
            'Symptoms': symptoms_input,
            'Drug': predicted_drug
        }])

        try:
            df_existing = pd.read_csv('drug_with_symptoms.csv')
            df_existing = pd.concat([df_existing, new_data], ignore_index=True)
        except FileNotFoundError:
            df_existing = new_data

        df_existing.to_csv('drug_with_symptoms.csv', index=False)
        st.info("✅ Patient data saved successfully.")
    else:
        st.warning("⚠️ Please enter your symptoms to get a recommendation.")
