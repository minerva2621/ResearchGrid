from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn


# Load model artifacts
kmeans, scaler, selected_features, cluster_to_tier = joblib.load("cluster_model.pkl")

app = FastAPI(
    title="Research Center Quality Classifier",
    description="Classifies research centers into Premium, Standard, or Basic categories",
    version="1.0.0"
)


# Input schema sample
class ResearchCenterInput(BaseModel):
    internalFacilitiesCount: float
    hospitals_10km: float
    pharmacies_10km: float
    facilityDiversity_10km: float
    facilityDensity_10km: float
    
    
    
 #Task 5 API   

@app.post("/predict")
def predict_quality(data: ResearchCenterInput):
    try:
        # Convert input to DataFrame

        
        input_df = pd.DataFrame([data.dict()])
        
        
        # Reorder columns
        input_df = input_df[selected_features]
        
        # Scale 
        X_scaled = scaler.transform(input_df)
        
        # Predict the cluster and map to quality tier
        cluster_label = kmeans.predict(X_scaled)[0]
        
        tier = cluster_to_tier.get(cluster_label, "Unknown")
        
        return {
            "predictedCategory": tier
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))











if __name__ == "__main__":
   
    uvicorn.run(app, host="0.0.0.0", port=8000)