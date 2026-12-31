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

### 2. Phân tích dữ liệu (EDA)

```bash
python -m notebooks.eda
```

### 3. Train ML models + Cross Validation

```bash
python -m src.train_ml
```

### 4. Train Deep Learning (BERT)

```bash
python -m src.train_dl
```

### 5. Chạy API

```bash
uvicorn src.api:app --reload
```

API endpoints:

- `GET /health` - Health check
- `POST /predict/ml` - Dự đoán bằng SVM
- `POST /predict/dl` - Dự đoán bằng BERT
- `POST /predict/compare` - So sánh ML vs DL

## Tech Stack

- **Data**: RSS crawling, keyword-based labeling
- **ML**: TF-IDF, Logistic Regression, Random Forest, SVM (scikit-learn)
- **DL**: BERT fine-tuning (PyTorch, Transformers)
- **Evaluation**: Classification Report, Confusion Matrix, 5-Fold CV
- **API**: FastAPI, Uvicorn
- **Visualization**: Matplotlib, Seaborn
