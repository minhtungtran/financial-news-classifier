"""
FastAPI server cho Financial News Classifier.
"""
import pickle
import os
from fastapi import FastAPI
from pydantic import BaseModel
import re

app = FastAPI(
    title="Financial News Classifier",
    description="Phân loại sentiment tin tức tài chính (positive/neutral/negative)",
    version="1.0.0"
)

# Load ML model (SVM) + TF-IDF
with open("models/best_model.pkl", "rb") as f:
    ml_model = pickle.load(f)
with open("models/tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\sàáảãạăắằẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    text: str
    label: str
    model: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/ml", response_model=PredictResponse)
def predict_ml(req: PredictRequest):
    """Dự đoán bằng ML model (SVM + TF-IDF)."""
    cleaned = preprocess_text(req.text)
    features = tfidf.transform([cleaned])
    label = ml_model.predict(features)[0]
    return PredictResponse(text=req.text, label=label, model="SVM")


@app.post("/predict/dl", response_model=PredictResponse)
def predict_dl(req: PredictRequest):
    """Dự đoán bằng Deep Learning model (BERT)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    label_names = ["positive", "neutral", "negative"]
    tokenizer = AutoTokenizer.from_pretrained("models/phobert")
    model = AutoModelForSequenceClassification.from_pretrained("models/phobert")
    model.eval()

    encoding = tokenizer(req.text, max_length=128, padding='max_length',
                         truncation=True, return_tensors='pt')

    with torch.no_grad():
        outputs = model(input_ids=encoding['input_ids'],
                        attention_mask=encoding['attention_mask'])
        pred = torch.argmax(outputs.logits, dim=1).item()

    return PredictResponse(text=req.text, label=label_names[pred], model="BERT")