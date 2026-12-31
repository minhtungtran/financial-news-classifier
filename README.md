
## Cài đặt
```bash
python -m venv venv
venv\Scripts\activate
pip install pandas scikit-learn matplotlib seaborn fastapi uvicorn requests torch transformers
```

## Sử dụng

### 1. Thu thập dữ liệu
```bash
python -m src.data_collector
```

### 2. Train ML models
```bash
python -m src.train_ml
```

### 3. Train Deep Learning (BERT)
```bash
python -m src.train_dl
```

### 4. Chạy API
```bash
uvicorn src.api:app --reload
```

API endpoints:
- `GET /health` - Health check
- `POST /predict/ml` - Dự đoán bằng SVM
- `POST /predict/dl` - Dự đoán bằng BERT

## Tech Stack
- Python, scikit-learn, PyTorch, Transformers
- TF-IDF, Logistic Regression, Random Forest, SVM
- BERT (bert-base-multilingual-cased)
- FastAPI, Uvicorn