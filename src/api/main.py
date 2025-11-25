"""
FastAPI application for personalized dementia prevention recommendations.
Connects the Frontend to the Causal ML Inference Engine.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import joblib
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Dementia Prevention Advisor API",
    description="ML-assisted optimization of dietary interventions against dementia risk",
    version="1.0.0"
)

# Add CORS middleware to allow Streamlit to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Models (Data Validation) ---

class PatientFeatures(BaseModel):
    """Patient features input payload."""
    age: float
    sex: int  # 0=Female, 1=Male
    bmi: Optional[float] = 25.0
    education: Optional[int] = 12
    apoe_e4_carrier: Optional[int] = 0
    
    # Dietary features
    mind_score: Optional[float] = 5.0
    mediterranean_score: Optional[float] = 3.0
    
    # Clinical features
    comorbidity_count: Optional[int] = 0
    blood_pressure_systolic: Optional[float] = 120.0
    cholesterol_total: Optional[float] = 200.0
    
    # Lifestyle
    physical_activity_level: Optional[int] = 1
    smoking_status: Optional[int] = 0


class RecommendationResponse(BaseModel):
    """Dietary recommendation response payload."""
    patient_id: Optional[str] = None
    recommended_diet: str
    expected_risk_reduction: float
    confidence_level: str
    baseline_risk: float
    post_intervention_risk: float
    
    # Explanation
    top_risk_factors: List[Dict[str, float]]
    top_protective_factors: List[Dict[str, float]]
    
    # Dietary recommendations
    specific_recommendations: List[str]
    adherence_tips: List[str]


class PopulationAnalysisRequest(BaseModel):
    """Request for population-level analysis."""
    subgroup: Optional[str] = None
    intervention_type: str = "mind_diet"


# --- Global Model Registry ---
models = {
    "causal": None,
    "policy": None
}

@app.on_event("startup")
async def load_models():
    """Load trained ML models from disk on startup."""
    model_dir = "models"
    causal_path = os.path.join(model_dir, "causal_model.pkl")
    policy_path = os.path.join(model_dir, "policy_model.pkl")
    
    logger.info("Startup: Loading ML models...")
    
    if os.path.exists(causal_path) and os.path.exists(policy_path):
        try:
            models["causal"] = joblib.load(causal_path)
            models["policy"] = joblib.load(policy_path)
            logger.info("✅ Models loaded successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to load models: {e}")
    else:
        logger.warning("⚠️ Model files not found. API will run in 'Heuristic Fallback' mode.")
        logger.warning("   (Run 'python train_pipeline.py' to train actual models)")


# --- API Endpoints ---

@app.get("/")
async def root():
    """Root endpoint for status check."""
    return {
        "message": "Dementia Prevention Advisor API is running",
        "version": "1.0.0",
        "status": "active",
        "models_loaded": models["causal"] is not None
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "mode": "ml_inference" if models["causal"] else "heuristic"}


@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendation(patient: PatientFeatures):
    """
    Generate personalized dietary recommendation.
    Uses Causal ML model to estimate Treatment Effect (CATE) if available.
    """
    try:
        logger.info(f"Generating recommendation for patient: Age={patient.age}, APOE={patient.apoe_e4_carrier}")
        
        # 1. Prepare Input Data (Ensure column order matches training)
        patient_data = {
            'age': [patient.age],
            'sex': [patient.sex],
            'bmi': [patient.bmi],
            'education': [patient.education],
            'apoe_e4_carrier': [patient.apoe_e4_carrier],
            'mind_score': [patient.mind_score],
            'mediterranean_score': [patient.mediterranean_score],
            'comorbidity_count': [patient.comorbidity_count],
            'blood_pressure_systolic': [patient.blood_pressure_systolic],
            'cholesterol_total': [patient.cholesterol_total],
            'physical_activity_level': [patient.physical_activity_level],
            'smoking_status': [patient.smoking_status]
        }
        df = pd.DataFrame(patient_data)

        # 2. Inference Logic
        if models["causal"] is not None:
            # --- REAL ML INFERENCE ---
            
            # Estimate CATE (Conditional Average Treatment Effect)
            # "How much does the MIND diet reduce risk for THIS specific person?"
            cate = models["causal"].estimate_heterogeneous_effects(df)[0]
            
            # Estimate Baseline Risk (P(Y|X, T=0))
            # We access the internal outcome model for the control group
            # (Assuming DoublyRobustEstimator structure from estimators.py)
            try:
                baseline_risk = models["causal"].estimator.outcome_model_0.predict(df)[0]
            except AttributeError:
                # Fallback if specific estimator structure differs
                baseline_risk = 0.05 + (0.1 if patient.age > 75 else 0.0) 

            # Normalize values for presentation (ML outputs can sometimes be unbounded)
            # Assume outcome is 'risk score' or 'cognitive decline', we map to probability 0-1
            baseline_risk = float(np.clip(baseline_risk, 0.01, 0.95))
            
            # Risk reduction is the CATE (if positive)
            expected_reduction = float(cate) if cate > 0 else 0.0
            
            # Determine confidence based on CATE magnitude
            if expected_reduction > 1.0: # Strong signal
                confidence = "High"
            elif expected_reduction > 0.2:
                confidence = "Moderate"
            else:
                confidence = "Low"

        else:
            # --- HEURISTIC FALLBACK (Demo Mode) ---
            logger.info("Using heuristic fallback logic.")
            baseline_risk = estimate_baseline_risk_heuristic(df)
            cate = estimate_cate_heuristic(df)
            expected_reduction = max(0.0, cate)
            confidence = "Moderate"

        # 3. Generate Post-Intervention Metrics
        post_intervention_risk = max(0.01, baseline_risk - expected_reduction)
        
        # 4. Determine Diet Recommendation Strategy
        if expected_reduction > 0.5:
            rec_diet = "Strict MIND Diet Protocol"
            specific_recs = [
                "Essential: Leafy greens 6+ times/week",
                "Essential: Berries 2+ times/week",
                "Strictly limit red meat (<3 servings/week)",
                "Eliminate butter/margarine (<1 tbsp/day)"
            ]
        elif expected_reduction > 0.1:
            rec_diet = "Mediterranean-Style Diet"
            specific_recs = [
                "Focus on whole grains and olive oil",
                "Fish intake at least once a week",
                "Increase legume consumption"
            ]
        else:
            rec_diet = "General Healthy Balanced Diet"
            specific_recs = [
                "Maintain variety in fruits and vegetables",
                "Stay hydrated",
                "Limit processed sugars"
            ]

        # 5. Explainability (Risk Factors)
        # Simplified shap-like feature attribution
        risk_factors = []
        if patient.age > 70:
            risk_factors.append({"factor": "Advanced Age", "impact": 0.15})
        if patient.apoe_e4_carrier == 1:
            risk_factors.append({"factor": "Genetic Susceptibility (APOE ε4)", "impact": 0.25})
        if patient.comorbidity_count > 2:
            risk_factors.append({"factor": "Multiple Comorbidities", "impact": 0.10})
            
        protective_factors = []
        if patient.education > 16:
            protective_factors.append({"factor": "High Education Level", "impact": -0.05})
        if patient.physical_activity_level >= 3:
            protective_factors.append({"factor": "High Physical Activity", "impact": -0.08})

        # 6. Adherence Tips
        tips = [
            "Meal prep on weekends to ensure compliance",
            "Use a diet tracking app to monitor MIND score",
            "Find social support for dietary changes"
        ]

        return RecommendationResponse(
            recommended_diet=rec_diet,
            expected_risk_reduction=float(expected_reduction),
            confidence_level=confidence,
            baseline_risk=float(baseline_risk),
            post_intervention_risk=float(post_intervention_risk),
            top_risk_factors=risk_factors,
            top_protective_factors=protective_factors,
            specific_recommendations=specific_recs,
            adherence_tips=tips
        )
        
    except Exception as e:
        logger.error(f"Error generating recommendation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/population-analysis")
async def population_analysis(request: PopulationAnalysisRequest):
    """
    Analyze population-level intervention effects.
    (Simulated for now, would aggregate batch predictions in production)
    """
    try:
        # Simulate population analysis based on request parameters
        if request.intervention_type == "mind_diet":
            ate = 0.08  # 8% reduction
            prevented_cases = 12000 
        elif request.intervention_type == "mediterranean_diet":
            ate = 0.06
            prevented_cases = 9000
        else:
            ate = 0.03
            prevented_cases = 4500
        
        return {
            "intervention": request.intervention_type,
            "average_treatment_effect": ate,
            "prevented_cases_per_100k": prevented_cases,
            "number_needed_to_treat": int(1 / ate) if ate > 0 else None,
            "cost_effectiveness": "High",
            "subgroup_effects": {
                "apoe_e4_carriers": {"ate": ate * 1.5, "n": 15000},
                "age_65plus": {"ate": ate * 1.2, "n": 45000}
            }
        }
        
    except Exception as e:
        logger.error(f"Error in population analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# --- Helper Functions (Fallbacks) ---

def estimate_baseline_risk_heuristic(df: pd.DataFrame) -> float:
    """Fallback risk estimation when model is missing."""
    age = df['age'].values[0]
    apoe = df['apoe_e4_carrier'].values[0]
    risk = 0.05
    if age > 65: risk += 0.10
    if age > 75: risk += 0.15
    if apoe == 1: risk += 0.20
    return min(risk, 0.9)

def estimate_cate_heuristic(df: pd.DataFrame) -> float:
    """Fallback treatment effect estimation."""
    mind_score = df['mind_score'].values[0]
    cate = 0.05
    if df['apoe_e4_carrier'].values[0] == 1: cate += 0.03 # Higher benefit for carriers
    if mind_score > 8: cate *= 0.5 # Diminishing returns
    return cate


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)