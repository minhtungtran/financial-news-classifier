"""
FastAPI server cho Financial News Classifier.
"""
import pickle
import os
import re
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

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

# Load BERT model 1 lần khi khởi động
LABEL_NAMES = ["positive", "neutral", "negative"]
dl_tokenizer = AutoTokenizer.from_pretrained("models/phobert")
dl_model = AutoModelForSequenceClassification.from_pretrained("models/phobert")
dl_model.eval()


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
    confidence: float

class CompareResponse(BaseModel):
    text: str
    ml_label: str
    dl_label: str
    ml_confidence: float
    dl_confidence: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/ml", response_model=PredictResponse)
def predict_ml(req: PredictRequest):
    """Dự đoán bằng ML model (SVM + TF-IDF)."""
    cleaned = preprocess_text(req.text)
    features = tfidf.transform([cleaned])
    label = ml_model.predict(features)[0]
    # SVM decision function as confidence
    scores = ml_model.decision_function(features)[0]
    confidence = float(max(scores)) if hasattr(scores, '__iter__') else float(abs(scores))
    return PredictResponse(text=req.text, label=label, model="SVM", confidence=round(confidence, 4))


@app.post("/predict/dl", response_model=PredictResponse)
def predict_dl(req: PredictRequest):
    """Dự đoán bằng Deep Learning model (BERT)."""
    encoding = dl_tokenizer(req.text, max_length=128, padding='max_length',
                            truncation=True, return_tensors='pt')
    with torch.no_grad():
        outputs = dl_model(input_ids=encoding['input_ids'],
                           attention_mask=encoding['attention_mask'])
        probs = torch.softmax(outputs.logits, dim=1)
        confidence, pred = torch.max(probs, dim=1)

    return PredictResponse(
        text=req.text,
        label=LABEL_NAMES[pred.item()],
        model="BERT",
        confidence=round(confidence.item(), 4)
    )


@app.post("/predict/compare", response_model=CompareResponse)
def predict_compare(req: PredictRequest):
    """So sánh kết quả ML vs DL."""
    # ML
    cleaned = preprocess_text(req.text)
    features = tfidf.transform([cleaned])
    ml_label = ml_model.predict(features)[0]
    ml_scores = ml_model.decision_function(features)[0]
    ml_conf = float(max(ml_scores)) if hasattr(ml_scores, '__iter__') else float(abs(ml_scores))

    # DL
    encoding = dl_tokenizer(req.text, max_length=128, padding='max_length',
                            truncation=True, return_tensors='pt')
    with torch.no_grad():
        outputs = dl_model(input_ids=encoding['input_ids'],
                           attention_mask=encoding['attention_mask'])
        probs = torch.softmax(outputs.logits, dim=1)
        dl_conf, dl_pred = torch.max(probs, dim=1)

    return CompareResponse(
        text=req.text,
        ml_label=ml_label,
        dl_label=LABEL_NAMES[dl_pred.item()],
        ml_confidence=round(ml_conf, 4),
        dl_confidence=round(dl_conf.item(), 4)
    )