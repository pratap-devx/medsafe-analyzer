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
    generic_jan_aushadhi_name: str = Field(
        description="Exact generic chemical composition and strength for Jan Aushadhi comparison (e.g., Paracetamol 650 mg)"
    )
    prescribed_dosage: str = Field(description="Dosage, frequency, and route")
    plain_language_purpose: str = Field(description="Simple explanation of what it does in the requested language")

class PillScheduleItem(BaseModel):
    medicine_name: str = Field(description="Brand and generic name of the medicine")
    morning: str = Field(description="Morning dose & timing (e.g., '1 tab (8:00 AM)' or '-')")
    afternoon: str = Field(description="Afternoon dose & timing (e.g., '1 tab (2:00 PM)' or '-')")
    night: str = Field(description="Night dose & timing (e.g., '1 tab (9:00 PM)' or '-')")
    food_and_spacing_note: str = Field(
        description="Before/After food instruction and spacing gap if it conflicts with another medicine in the prescription"
    )

class DrugInteraction(BaseModel):
    drugs_involved: List[str] = Field(description="The two or more drugs interacting")
    severity: str = Field(description="Severe, Moderate, or Minor")
    explanation: str = Field(description="Plain-language explanation of the risk in the requested language")

class SafetyReport(BaseModel):
    patient_summary: str = Field(description="Warm, clear overall summary in the user's selected language")
    patient_context_alerts: List[str] = Field(
        description="Specific warnings based on patient's Age, Allergies, or Pregnancy/Breastfeeding status"
    )
    drug_interactions: List[DrugInteraction]
    duplicate_ingredients: List[str] = Field(description="Warnings for duplicate active ingredients")
    dosage_warnings: List[str] = Field(description="Warnings for dosage or timing issues")
    daily_pill_schedule: List[PillScheduleItem] = Field(
        description="Structured daily timetable converting shorthand like 1-0-1 or SOS with proper spacing"
    )
    extracted_medicines: List[MedicineDetail]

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

def analyze_prescription(
    api_key: str,
    language: str,
    age: int,
    allergies: str,
    pregnancy_status: str,
    text_input: str,
    uploaded_files,
    camera_photo
) -> SafetyReport:
    client = genai.Client(api_key=api_key)
    contents = []

    allergy_text = allergies.strip() if allergies.strip() else "None reported"

    prompt = f"""
You are an expert clinical pharmacist assistant in India. Analyze the prescription carefully and respond entirely in **{language}** (keep medicine brand names and exact generic chemical salt names readable in English alongside the {language} explanation so pharmacists can read them).

Patient Profile Context:
- Age: {age} years
- Known Allergies: {allergy_text}
- Pregnancy / Breastfeeding Status: {pregnancy_status}

Tasks:
1. **Prescription & Drug Interaction Checker**: Extract all medicines, identify severe/moderate/minor drug-drug interactions, flag duplicate active ingredients across different Indian brands, and flag excessive dosages.
2. **Patient Context Safety Check**: Check every medicine against the patient's Age ({age} yrs — flag pediatric or geriatric risks), Known Allergies ({allergy_text}), and Pregnancy/Breastfeeding status ({pregnancy_status}). Put any matches or warnings in `patient_context_alerts`.
3. **Daily Pill Schedule & Timing Chart**: Convert prescription shorthand (such as 1-0-1, 1-1-1, 0-0-1, OD, BD, TDS, SOS) into a clear Morning, Afternoon, and Night schedule. Specify Before Food / After Food, and **automatically space out** medicines that interact if taken at the exact same minute (for example, spacing antacids/calcium/iron at least 2 hours apart from antibiotics or thyroid medication).
4. **Generic Medicine & Jan Aushadhi Alternatives**: For every prescribed brand, provide the exact generic chemical salt composition and strength (e.g., for 'Dolo 650', output 'Paracetamol 650 mg (Available at Jan Aushadhi Kendra)').
5. **Plain-Language Summary**: Write an empathetic, easy-to-understand summary for the patient in **{language}**.
"""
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

    if camera_photo is not None:
        contents.append(Image.open(BytesIO(camera_photo.getvalue())))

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

st.title("💊 MedSafe: Prescription & Drug Safety Assistant")
st.markdown(
    "Check **drug interactions**, generate a **daily pill schedule**, find **Jan Aushadhi generic equivalents**, "
    "and verify safety based on **age, allergies, and pregnancy status**."
)

# Automatically pull API key from Streamlit Secrets
api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")

# Sidebar: Patient Context Filters (Items 4 & 5)
with st.sidebar:
    st.header("🧑‍⚕️ Patient Context Filters")
    st.caption("Optional details to personalize dosage & safety checks:")

    age = st.number_input("Patient Age (Years)", min_value=0, max_value=120, value=30, step=1)
    allergies = st.text_input(
        "Known Drug Allergies",
        placeholder="e.g., Penicillin, Sulfa, Ibuprofen, None"
    )
    pregnancy_status = st.selectbox(
        "Pregnancy / Breastfeeding Status",
        [
            "Not Applicable / No",
            "Pregnant (1st Trimester)",
            "Pregnant (2nd Trimester)",
            "Pregnant (3rd Trimester)",
            "Breastfeeding / Lactating"
        ]
    )

    st.divider()
    st.warning(
        "**Medical Disclaimer:** For informational purposes only. "
        "Always consult a doctor or pharmacist before changing medications."
    )

# Step 1: Required Language Selection First
st.subheader("🌐 Step 1: Choose Your Preferred Language")
selected_language = st.selectbox(
    "Select the language for your safety report, schedule, and instructions:",
    [
        "Select a language...",
        "English",
        "Kannada (ಕನ್ನಡ)",
        "Hindi (हिन्दी)",
        "Tamil (தமிழ்)",
        "Telugu (తెలుగు)",
        "Malayalam (മലയാളം)",
        "Marathi (मराठी)",
        "Bengali (বাংলা)"
    ]
)

st.divider()

# Step 2: Prescription & Drug Interaction Checker (Text, Upload, or Camera)
st.subheader("📄 Step 2: Enter or Capture Prescription")
tab_text, tab_upload, tab_camera = st.tabs([
    "✍️ Type Medicines",
    "📁 Upload File (PDF / Image)",
    "📸 Take Photo with Camera"
])

with tab_text:
    text_input = st.text_area(
        "Enter Medicines & Dosages",
        placeholder="Example:\n1. Tab. Augmentin 625 Duo - 1-0-1 after food\n2. Tab. Gelusil - 1-1-1 before food\n3. Tab. Dolo 650 - SOS for fever",
        height=160
    )

with tab_upload:
    uploaded_files = st.file_uploader(
        "Upload Prescription (PNG, JPG, PDF)",
        type=["png", "jpg", "jpeg", "pdf"],
        accept_multiple_files=True
    )

with tab_camera:
    enable_cam = st.checkbox("Turn on Camera to snap prescription")
    camera_photo = st.camera_input("Capture clear photo of prescription") if enable_cam else None

st.write("")

if st.button("Analyze Prescription", type="primary", use_container_width=True):
    if selected_language == "Select a language...":
        st.warning("Please select your preferred language in Step 1 before analyzing.")
    elif not api_key:
        st.error("Server configuration error: API key is not configured in Streamlit Secrets.")
    elif not text_input.strip() and not uploaded_files and camera_photo is None:
        st.warning("Please type medicines, upload a file, or capture a photo first.")
    else:
        with st.spinner(f"Analyzing prescription and generating report in {selected_language}..."):
            try:
                report = analyze_prescription(
                    api_key=api_key,
                    language=selected_language,
                    age=age,
                    allergies=allergies,
                    pregnancy_status=pregnancy_status,
                    text_input=text_input,
                    uploaded_files=uploaded_files,
                    camera_photo=camera_photo
                )

                st.divider()

                # Plain-Language Summary
                st.subheader("📋 Plain-Language Summary")
                st.info(report.patient_summary)

                # Patient Context Alerts (Age, Allergy, Pregnancy)
                if report.patient_context_alerts:
                    st.subheader("🚨 Patient-Specific Safety Alerts (Age / Allergy / Pregnancy)")
                    for alert in report.patient_context_alerts:
                        st.error(f"**Safety Alert:** {alert}")

                # 1. Drug Interactions, Duplicate Ingredients & Dosage Warnings
                st.subheader("1️⃣ Drug Interaction & Dosage Safety Check")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("#### ⚠️ Drug Interactions")
                    if report.drug_interactions:
                        for item in report.drug_interactions:
                            badge = "🔴" if item.severity.lower() == "severe" else "🟠"
                            drugs = ", ".join(item.drugs_involved)
                            st.error(f"{badge} **{drugs} ({item.severity})**\n\n{item.explanation}")
                    else:
                        st.success("No major drug-drug interactions detected.")

                with c2:
                    st.markdown("#### 👯 Duplicate Ingredients")
                    if report.duplicate_ingredients:
                        for dup in report.duplicate_ingredients:
                            st.warning(f"**Duplicate Alert:** {dup}")
                    else:
                        st.success("No duplicate active ingredients found.")

                with c3:
                    st.markdown("#### ⚖️ Dosage Warnings")
                    if report.dosage_warnings:
                        for warn in report.dosage_warnings:
                            st.warning(f"**Dosage Note:** {warn}")
                    else:
                        st.success("No immediate dosage red flags detected.")

                st.divider()

                # 2. Daily Pill Schedule & Timing Chart
                st.subheader("2️⃣ Daily Pill Schedule & Timing Chart")
                if report.daily_pill_schedule:
                    schedule_rows = [
                        {
                            "Medicine": item.medicine_name,
                            "🌅 Morning": item.morning,
                            "☀️ Afternoon": item.afternoon,
                            "🌙 Night": item.night,
                            "🍽️ Food & Spacing Instructions": item.food_and_spacing_note,
                        }
                        for item in report.daily_pill_schedule
                    ]
                    st.table(schedule_rows)

                st.divider()

                # 3. Generic Medicine & Jan Aushadhi Alternatives
                st.subheader("3️⃣ Generic Medicine & Jan Aushadhi Alternatives")
                for med in report.extracted_medicines:
                    title = f"**{med.brand_or_written_name}** — *{med.prescribed_dosage}*"
                    with st.expander(title, expanded=True):
                        st.success(f"**Generic / Jan Aushadhi Composition:** {med.generic_jan_aushadhi_name}")
                        st.write(f"**What it does:** {med.plain_language_purpose}")

            except Exception as e:
                st.error(f"An error occurred during analysis: {str(e)}")
