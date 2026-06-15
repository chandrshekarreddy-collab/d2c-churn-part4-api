from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import pickle
import pandas as pd

# 1. Initialize the FastAPI App
app = FastAPI(
    title="D2C Churn Intelligence API",
    description="Internal scoring service for customer retention targeting.",
    version="1.0.0"
)

# 2. Load the trained Machine Learning Model
try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    model = None
    print("CRITICAL ERROR: model.pkl not found in the root directory.")

# 3. Define Pydantic Validation Models
class CustomerPayload(BaseModel):
    customer_id: str
    features: Dict[str, float]  # Accepts any numeric features required by the model

class BatchPayload(BaseModel):
    customers: List[CustomerPayload]

# 4. Helper Function for Prediction Logic
def generate_prediction(features: dict) -> dict:
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    
    # Convert incoming dict to a Pandas DataFrame (model expects 2D array/DataFrame)
    df = pd.DataFrame([features])
    
    # Get probability of churn (Class 1)
    try:
        churn_prob = float(model.predict_proba(df)[:, 1][0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Feature mismatch or prediction error: {str(e)}")
    
    # Apply the custom business threshold from Part 3
    CUSTOM_THRESHOLD = 0.40
    predicted_class = 1 if churn_prob >= CUSTOM_THRESHOLD else 0
    
    # Generate business-friendly risk explanations
    if churn_prob >= 0.70:
        risk_level = "High Risk"
        explanation = "Critical churn probability. Immediate retention intervention recommended."
    elif churn_prob >= CUSTOM_THRESHOLD:
        risk_level = "Medium Risk"
        explanation = "Elevated churn risk. Monitor behavior and consider a targeted campaign."
    else:
        risk_level = "Low Risk"
        explanation = "Customer is likely to remain active. No immediate action needed."
        
    return {
        "churn_probability": round(churn_prob, 4),
        "predicted_class": predicted_class,
        "risk_level": risk_level,
        "risk_explanation": explanation
    }

# --- API ENDPOINTS ---

@app.get("/health")
def health_check():
    """Simple endpoint to verify the API is running."""
    status = "ok" if model is not None else "degraded - model missing"
    return {"status": status}

@app.post("/predict")
def predict_single_customer(payload: CustomerPayload):
    """Predict churn risk for a single customer."""
    result = generate_prediction(payload.features)
    
    return {
        "customer_id": payload.customer_id,
        "churn_probability": result["churn_probability"],
        "predicted_class": result["predicted_class"],
        "risk_level": result["risk_level"],
        "risk_explanation": result["risk_explanation"]
    }

@app.post("/batch_predict")
def predict_batch_customers(payload: BatchPayload):
    """Predict churn risk for multiple customers at once."""
    results = []
    for cust in payload.customers:
        pred = generate_prediction(cust.features)
        results.append({
            "customer_id": cust.customer_id,
            "churn_probability": pred["churn_probability"],
            "predicted_class": pred["predicted_class"],
            "risk_level": pred["risk_level"]
        })
        
    return {"batch_results": results}