from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import joblib


# Import preprocessing pipeline
from preprocessing import build_text

app = FastAPI()

# Load model from A1
try:
    model = joblib.load("model.pkl")
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

# Define an input class based on preprocessing
class PredictionInput(BaseModel):
    text: Optional[str] = None
    generic_text: Optional[str] = None
    brand_text: Optional[str] = ""

@app.post("/predict")
def predict(data: PredictionInput):
    if model is None:
        return {"error": "Machine learning model is not loaded."}

    # Determine input text sources
    g_text = data.generic_text if data.generic_text else data.text
    b_text = data.brand_text

    if not g_text:
        return {"error: Invalid input. Please provide 'text' or 'generic_text'."}

    try:
        # run text through preprocessing pipeline
        processed_input = build_text(generic_text=g_text, brand_text=b_text)

        # Feed clean string into model
        # Note: if model expects list of strings(wrap it)
        prediction = model.predict([processed_input])

        return {
            "input_preview": processed_input[:100],
            "prediction": str(prediction[0])
        }
    except Exception as e:
        return {"error" : f"Prediction failed during processing: {str(e)}"}
    