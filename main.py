from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib, numpy as np, pandas as pd

app = FastAPI(title="Meningitis Prediction API")

# Allow your frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models once at startup
model_diag     = joblib.load("model_diag.pkl")
model_stage    = joblib.load("model_stage.pkl")
label_encoders = joblib.load("label_encoders.pkl")
imputer        = joblib.load("imputer.pkl")
scaler         = joblib.load("scaler.pkl")
FEATURE_NAMES  = joblib.load("feature_names.pkl")

CATEGORICAL_COLS = [
    'Gender', 'Vaccination_Status', 'Comorbidities',
    'Previous_Meningitis_History', 'Petechiae', 'Seizures',
    'Altered_Mental_Status', 'CSF_Culture_Result'
]

# ── RISK HELPER ───────────────────────────────────────────────
def get_risk(stage: str) -> dict:
    s = stage.lower()
    if "3" in s or "iii" in s:
        return {
            "risk_level"  : "High",
            "risk_color"  : "red",
            "risk_heading": "High risk — immediate medical attention required",
            "risk_message": (
                "The model detected signs consistent with advanced-stage meningitis. "
                "Please go to the nearest emergency room immediately."
            ),
        }
    elif "2" in s or "ii" in s:
        return {
            "risk_level"  : "Moderate",
            "risk_color"  : "blue",
            "risk_heading": "Moderate risk — please visit your doctor soon",
            "risk_message": (
                "The model detected indicators suggesting moderate-stage meningitis. "
                "Please consult a doctor promptly."
            ),
        }
    else:
        return {
            "risk_level"  : "Low",
            "risk_color"  : "green",
            "risk_heading": "Low risk — no signs of meningitis detected",
            "risk_message": (
                "Indicators appear within normal range. "
                "Consult a doctor as a precaution."
            ),
        }

# ── INPUT SCHEMA ──────────────────────────────────────────────
class PatientData(BaseModel):
    Age: float
    Gender: str
    Vaccination_Status: str
    Comorbidities: str
    Previous_Meningitis_History: str
    Petechiae: str
    Seizures: str
    Altered_Mental_Status: str
    GCS_Score: float
    Procalcitonin: float
    CRP_Level: float
    Blood_WBC_Count: float
    CSF_WBC_Count: float
    CSF_Glucose: float
    CSF_Protein: float
    CSF_to_Blood_Glucose_Ratio: float
    CSF_Neutrophils_pct: float
    CSF_Lymphocytes_pct: float
    CSF_Culture_Result: str

@app.get("/")
def root():
    return {"message": "Meningitis Prediction API is running"}

@app.post("/predict")
def predict(patient: PatientData):
    raw = {
        'Age'                        : patient.Age,
        'Gender'                     : patient.Gender,
        'Vaccination_Status'         : patient.Vaccination_Status,
        'Comorbidities'              : patient.Comorbidities,
        'Previous_Meningitis_History': patient.Previous_Meningitis_History,
        'Petechiae'                  : patient.Petechiae,
        'Seizures'                   : patient.Seizures,
        'Altered_Mental_Status'      : patient.Altered_Mental_Status,
        'GCS_Score'                  : patient.GCS_Score,
        'Procalcitonin'              : patient.Procalcitonin,
        'CRP_Level'                  : patient.CRP_Level,
        'Blood_WBC_Count'            : patient.Blood_WBC_Count,
        'CSF_WBC_Count'              : patient.CSF_WBC_Count,
        'CSF_Glucose'                : patient.CSF_Glucose,
        'CSF_Protein'                : patient.CSF_Protein,
        'CSF_to_Blood_Glucose_Ratio' : patient.CSF_to_Blood_Glucose_Ratio,
        'CSF_Neutrophils_%'          : patient.CSF_Neutrophils_pct,
        'CSF_Lymphocytes_%'          : patient.CSF_Lymphocytes_pct,
        'CSF_Culture_Result'         : patient.CSF_Culture_Result,
    }

    row = pd.DataFrame([raw])

    for col in CATEGORICAL_COLS:
        val   = str(row[col].iloc[0])
        known = list(label_encoders[col].classes_)
        if val not in known:
            val = known[0]
        row[col] = label_encoders[col].transform([val])

    row_imp    = imputer.transform(row)
    row_scaled = scaler.transform(row_imp)

    diag        = model_diag.predict(row_scaled)[0]
    stage       = model_stage.predict(row_scaled)[0]
    diag_proba  = dict(zip(model_diag.classes_,  model_diag.predict_proba(row_scaled)[0].round(3)))
    stage_proba = dict(zip(model_stage.classes_, model_stage.predict_proba(row_scaled)[0].round(3)))

    return {
        "diagnosis"           : diag,
        "diagnosis_confidence": diag_proba,
        "stage"               : stage,
        "stage_confidence"    : stage_proba,
        **get_risk(stage),          # adds risk_level, risk_color, risk_heading, risk_message
    }