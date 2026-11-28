import os
import json
import fitz  # PyMuPDF
from PIL import Image
from io import BytesIO
from pydantic import BaseModel, Field
from typing import List
import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 1. Define Structured Output Schema via Pydantic
# ---------------------------------------------------------
class MedicineDetail(BaseModel):
    brand_or_written_name: str = Field(description="Name as written in the prescription")
    active_ingredients: List[str] = Field(description="Generic active pharmaceutical ingredients")
    prescribed_dosage: str = Field(description="Dosage, frequency, and route (e.g., 500mg twice daily)")
    plain_language_purpose: str = Field(description="Simple, jargon-free explanation of what this medicine does")

class DrugInteraction(BaseModel):
    drugs_involved: List[str] = Field(description="The two or more drugs interacting")
    severity: str = Field(description="Severe, Moderate, or Minor")
    explanation: str = Field(description="Plain-language explanation of the interaction risk")

class SafetyReport(BaseModel):
    extracted_medicines: List[MedicineDetail]
    drug_interactions: List[DrugInteraction]
    duplicate_ingredients: List[str] = Field(description="Warnings if multiple medicines share the same active ingredient")
    dosage_warnings: List[str] = Field(description="Warnings for unusually high doses, timing conflicts, or missing instructions")
    patient_summary: str = Field(description="A warm, clear, jargon-free summary for the patient")

# ---------------------------------------------------------
# 2. Helper Functions for File Processing & AI Analysis
# ---------------------------------------------------------
def extract_images_from_pdf(pdf_bytes: bytes) -> List[Image.Image]:
    """Converts PDF pages into PIL Images for multimodal vision processing."""
    images = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=200)
        img = Image.open(BytesIO(pix.tobytes("png")))
        images.append(img)
    return images

def analyze_prescription(api_key: str, text_input: str, uploaded_files) -> SafetyReport:
    """Sends text and/or prescription images to Gemini for structured clinical safety analysis."""
    client = genai.Client(api_key=api_key)
    
    contents = []
    prompt = """
    You are an expert clinical pharmacist assistant. Analyze the provided prescription text and/or images.
    1. Extract every medicine, identify its generic active ingredients, and translate its purpose into simple, everyday language.
    2. Check for harmful drug-drug interactions among the listed medicines.
    3. Flag any duplicate active ingredients (e.g., taking two different brands that both contain Paracetamol/Acetaminophen).
    4. Flag any dosage warnings (e.g., exceeding standard adult daily limits, confusing frequency, or missing crucial food/timing instructions).
    5. Provide a clear, empathetic summary for the patient.
    """
    contents.append(prompt)

    if text_input.strip():
        contents.append(f"Patient/User Entered Medicine List:\n{text_input}")

    if uploaded_files:
        for file in uploaded_files:
            file_bytes = file.read()
            if file.type == "application/pdf":
                pdf_images = extract_images_from_pdf(file_bytes)
                contents.extend(pdf_images)
            else:
                img = Image.open(BytesIO(file_bytes))
                contents.append(img)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SafetyReport,
            temperature=0.1,
        ),
    )
    
    report_dict = json.loads(response.text)
    return SafetyReport(**report_dict)

# ---------------------------------------------------------
# 3. Streamlit User Interface
# ---------------------------------------------------------
st.set_page_config(page_title="MedSafe Prescription Analyzer", page_icon="💊", layout="wide")

st.title("💊 MedSafe: Prescription & Drug Interaction Checker")
st.markdown(
    "Upload a prescription (Image/PDF) or type your medicines below to check for **drug interactions**, "
    "**duplicate ingredients**, and **dosage warnings** in plain language."
)

# Sidebar for API Key
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", ""))
    st.info("Get a free API key from Google AI Studio.")
    st.warning(
        "**Medical Disclaimer:** This tool is for informational purposes only and does not replace "
        "professional medical advice. Always consult your doctor or pharmacist before changing medications."
    )

# Input Section
col1, col2 = st.columns(2)
with col1:
    text_input = st.text_area(
        "Option 1: Enter Medicines & Dosages",
        placeholder="Example:\n1. Dolo 650mg - 1 tablet thrice a day\n2. Sumo Tablet - twice a day\n3. Aspirin 75mg - once daily",
        height=180
    )

with col2:
    uploaded_files = st.file_uploader(
        "Option 2: Upload Prescription (PNG, JPG, PDF)",
        type=["png", "jpg", "jpeg", "pdf"],
        accept_multiple_files=True
    )

if st.button("Analyze Prescription", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar.")
    elif not text_input.strip() and not uploaded_files:
        st.warning("Please enter at least one medicine or upload a prescription file.")
    else:
        with st.spinner("Analyzing medicines, active ingredients, and safety risks..."):
            try:
                report = analyze_prescription(api_key, text_input, uploaded_files)
                
                st.divider()
                st.subheader("📋 Plain-Language Summary")
                st.info(report.patient_summary)

                # Critical Alerts Row
                alert_col1, alert_col2, alert_col3 = st.columns(3)
                
                with alert_col1:
                    st.markdown("### ⚠️ Drug Interactions")
                    if report.drug_interactions:
                        for interaction in report.drug_interactions:
                            badge = "🔴" if interaction.severity.lower() == "severe" else "🟠"
                            st.error(f"{badge} **{', '.join(interaction.drugs_involved)} ({interaction.severity})**\n\n{interaction.explanation}")
                    else:
                        st.success("No major drug-drug interactions detected.")

                with alert_col2:
                    st.markdown("### 👯 Duplicate Ingredients")
                    if report.duplicate_ingredients:
                        for dup in report.duplicate_ingredients:
                            st.warning(f"**Duplicate Alert:** {dup}")
                    else:
                        st.success("No duplicate active ingredients found.")

                with alert_col3:
                    st.markdown("### ⚖️ Dosage Warnings")
                    if report.dosage_warnings:
                        for warn in report.dosage_warnings:
                            st.warning(f"**Dosage Note:** {warn}")
                    else:
                        st.success("No immediate dosage red flags detected.")

                # Detailed Breakdown Table
                st.subheader("🔍 Medicine Breakdown (Jargon Translated)")
                for med in report.extracted_medicines:
                    with st.expander(f"**{med.brand_or_written_name}** — *{med.prescribed_dosage}*", expanded=True):
                        st.write(f"**Active Ingredients:** {', '.join(med.
