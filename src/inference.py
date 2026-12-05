import time
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.preprocessing import clean_text


class SpamPredictor:
    def __init__(self, model_dir="models/indobert_spam"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text):
        start = time.perf_counter()
        cleaned = clean_text(text)
        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

        latency_ms = (time.perf_counter() - start) * 1000
        pred_idx = int(probs.argmax())
        label = "SPAM" if pred_idx == 1 else "HAM"

        return {
            "raw_text": text,
            "cleaned_text": cleaned,
            "label": label,
            "confidence": round(float(probs[pred_idx] * 100), 2),
            "prob_ham": round(float(probs[0] * 100), 2),
            "prob_spam": round(float(probs[1] * 100), 2),
            "latency_ms": round(float(latency_ms), 2),
            "device": str(self.device).upper(),
        }