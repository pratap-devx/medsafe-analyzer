import os
import time
import json
import fitz  # PyMuPDF
from PIL import Image
from io import BytesIO
from pydantic import BaseModel, Field
from typing import List
import streamlit as st
from google import genai
from google.genai import types

# 1. Define Structured Output Schema
class MedicineDetail(BaseModel):
    brand_or_written_name: str = Field(description="Name as written in the prescription")
    active_ingredients: List[str] = Field(description="Generic active ingredients")
    prescribed_dosage: str = Field(description="Dosage, frequency, and route")
    plain_language_purpose: str = Field(description="Simple explanation of what it does")

class DrugInteraction(BaseModel):
    drugs_involved: List[str] = Field(description="The two or more drugs interacting")
    severity: str = Field(description="Severe, Moderate, or Minor")
    explanation: str = Field(description="Plain-language explanation of the risk")

class SafetyReport(BaseModel):
    extracted_medicines: List[MedicineDetail]
    drug_interactions: List[DrugInteraction]
    duplicate_ingredients: List[str] = Field(description="Warnings for duplicate ingredients")
    dosage_warnings: List[str] = Field(description="Warnings for dosage or timing issues")
    patient_summary: str = Field(description="A warm, clear summary for the patient")

# 2. Helper Functions
def extract_images_from_pdf(pdf_bytes: bytes) -> List[Image.Image]:
    images = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=200)
        img = Image.open(BytesIO(pix.tobytes("png")))
        images.append(img)
    return images

def analyze_prescription(api_key: str, text_input: str, uploaded_files) -> SafetyReport:
    client = genai.Client(api_key=api_key)
    contents = []
    prompt = (
        "You are an expert clinical pharmacist assistant. Analyze the prescription:\n"
        "1. Extract every medicine, active ingredients, and plain-language purpose.\n"
        "2. Check for harmful drug-drug interactions.\n"
        "3. Flag any duplicate active ingredients across different brands.\n"
        "4. Flag any dosage warnings or timing conflicts.\n"
        "5. Provide a clear, empathetic summary for the patient."
    )
    contents.append(prompt)

    if text_input.strip():
        contents.append(f"Patient Entered Medicine List:\n{text_input}")

    if uploaded_files:
        for file in uploaded_files:
            file_bytes = file.read()
            if file.type == "application/pdf":
                contents.extend(extract_images_from_pdf(file_bytes))
            else:
                contents.append(Image.open(BytesIO(file_bytes)))

    models_to_try = [
        "gemini-3.8-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.8-pro"
    ]
    last_error = None

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SafetyReport,
                        temperature=0.1,
                    ),
                )
                return SafetyReport(**json.loads(response.text))
            except Exception as err:
                last_error = err
                err_str = str(err)
                if any(code in err_str for code in ["503", "UNAVAILABLE", "429", "404", "NOT_FOUND"]):
                    time.sleep(2)
                    continue
                raise err

    raise last_error

# 3. Streamlit User Interface
st.set_page_config(page_title="MedSafe Analyzer", page_icon="💊", layout="wide")

hide_streamlit_style = """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .stDeployButton {display: none;}
        [data-testid="stToolbar"] {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.title("💊 MedSafe: Prescription & Drug Interaction Checker")
st.markdown(
    "Upload a prescription (Image/PDF) or type your medicines below to check for "
    "**drug interactions**, **duplicate ingredients**, and **dosage warnings**."
)

# Automatically pull API key from Streamlit Secrets
api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")

with st.sidebar:
    st.header("About MedSafe")
    st.info("AI-powered checker for drug interactions, duplicate active ingredients, and dosage warnings.")
    st.warning(
        "**Medical Disclaimer:** For informational purposes only. "
        "Always consult a doctor or pharmacist before changing medications."
    )

col1, col2 = st.columns(2)
with col1:
    text_input = st.text_area(
        "Option 1: Enter Medicines & Dosages",
        placeholder="Example:\n1. Dolo 650mg - thrice a day\n2. Sumo Tablet - twice a day",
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
        st.error("Server configuration error: API key is not set in Streamlit Secrets.")
    elif not text_input.strip() and not uploaded_files:
        st.warning("Please enter at least one medicine or upload a file.")
    else:
        with st.spinner("Analyzing medicines and safety risks..."):
            try:
                report = analyze_prescription(api_key, text_input, uploaded_files)

                st.divider()
                st.subheader("📋 Plain-Language Summary")
                st.info(report.patient_summary)

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("### ⚠️ Drug Interactions")
                    if report.drug_interactions:
                        for item in report.drug_interactions:
                            badge = "🔴" if item.severity.lower() == "severe" else "🟠"
                            drugs = ", ".join(item.drugs_involved)
                            st.error(f"{badge} **{drugs} ({item.severity})**\n\n{item.explanation}")
                    else:
                        st.success("No major drug-drug interactions detected.")

                with c2:
                    st.markdown("### 👯 Duplicate Ingredients")
                    if report.duplicate_ingredients:
                        for dup in report.duplicate_ingredients:
                            st.warning(f"**Duplicate Alert:** {dup}")
                    else:
                        st.success("No duplicate active ingredients found.")

                with c3:
                    st.markdown("### ⚖️ Dosage Warnings")
                    if report.dosage_warnings:
                        for warn in report.dosage_warnings:
                            st.warning(f"**Dosage Note:** {warn}")
                    else:
                        st.success("No immediate dosage red flags detected.")

                st.subheader("🔍 Medicine Breakdown (Jargon Translated)")
                for med in report.extracted_medicines:
                    title = f"**{med.brand_or_written_name}** — *{med.prescribed_dosage}*"
                    ingredients = ", ".join(med.active_ingredients)
                    with st.expander(title, expanded=True):
                        st.write(f"**Active Ingredients:** {ingredients}")
                        st.write(f"**What it does:** {med.plain_language_purpose}")

            except Exception as e:
                st.error(f"An error occurred during analysis: {str(e)}")
