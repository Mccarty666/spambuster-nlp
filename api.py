from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.inference import SpamPredictor

app = FastAPI(title="SpamBuster NLP API", version="1.0.0")
predictor = SpamPredictor()


class SMSRequest(BaseModel):
    text: str


@app.get("/health")
def health_check():
    return {"status": "ok", "device": str(predictor.device).upper()}


@app.post("/predict")
def predict_sms(payload: SMSRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Teks SMS tidak boleh kosong.")
    return predictor.predict(payload.text)