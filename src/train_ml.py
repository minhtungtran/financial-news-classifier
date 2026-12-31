"""
Train các mô hình ML truyền thống: Logistic Regression, Random Forest, SVM.
"""
import json
import re
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def load_data():
    """Đọc data từ file JSON."""
    with open("data/raw_news.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    print(f"Tổng số bài: {len(df)}")
    print(f"Phân bổ nhãn:\n{df['label'].value_counts()}")
    return df


def preprocess_text(text):
    """Tiền xử lý text đơn giản cho tiếng Việt."""
    text = text.lower()
    text = re.sub(r'[^\w\sàáảãạăắằẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def train_and_evaluate():
    """Train 3 mô hình ML và so sánh kết quả."""
    # 1. Load data
    df = load_data()
    
    # Gộp title + description làm feature
    df['text'] = df['title'] + ' ' + df['description'].fillna('')
    df['text'] = df['text'].apply(preprocess_text)
    
    X = df['text']
    y = df['label']
    
    # 2. Chia train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")
    
    # 3. TF-IDF vectorization
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    print(f"TF-IDF features: {X_train_tfidf.shape[1]}")
    
    # 4. Train 3 models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel='linear', random_state=42),
    }
    
    results = {}
    best_model = None
    best_acc = 0
    best_name = ""
    
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training: {name}")
        print('='*50)
        
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=['positive', 'neutral', 'negative'])
        
        results[name] = {
            "accuracy": acc,
            "report": report,
            "confusion_matrix": cm,
            "predictions": y_pred
        }
        
        print(f"Accuracy: {acc:.4f}")
        print(report)
        
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_name = name
    
    print(f"\n>>> Model tốt nhất: {best_name} (Accuracy: {best_acc:.4f})")
    
    # 5. Lưu model tốt nhất
    os.makedirs("models", exist_ok=True)
    with open("models/best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("models/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    print(f"Đã lưu model: models/best_model.pkl")
    
    # 6. Vẽ confusion matrix cho model tốt nhất
    plot_confusion_matrix(
        results[best_name]["confusion_matrix"],
        ['positive', 'neutral', 'negative'],
        best_name
    )
    
    # 7. Vẽ biểu đồ so sánh accuracy
    plot_accuracy_comparison(results)
    
    return results


def plot_confusion_matrix(cm, labels, model_name):
    """Vẽ confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    
    os.makedirs("logs", exist_ok=True)
    plt.savefig("logs/confusion_matrix.png", dpi=150)
    print("Đã lưu: logs/confusion_matrix.png")
    plt.close()


def plot_accuracy_comparison(results):
    """Vẽ biểu đồ so sánh accuracy các model."""
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    
    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, accs, color=['#2196F3', '#4CAF50', '#FF9800'])
    
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{acc:.2%}', ha='center', fontsize=12)
    
    plt.ylim(0, 1.1)
    plt.ylabel('Accuracy')
    plt.title('So sánh Accuracy các mô hình ML')
    plt.tight_layout()
    plt.savefig("logs/accuracy_comparison.png", dpi=150)
    print("Đã lưu: logs/accuracy_comparison.png")
    plt.close()

def cross_validate_models():
    """5-Fold Cross Validation cho các mô hình ML."""
    from sklearn.model_selection import cross_val_score
    
    df = load_data()
    df['text'] = df['title'] + ' ' + df['description'].fillna('')
    df['text'] = df['text'].apply(preprocess_text)
    
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = tfidf.fit_transform(df['text'])
    y = df['label']
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel='linear', random_state=42),
    }
    
    print("\n" + "="*50)
    print("5-FOLD CROSS VALIDATION")
    print("="*50)
    
    cv_results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        cv_results[name] = {
            "mean": round(float(scores.mean()), 4),
            "std": round(float(scores.std()), 4),
            "scores": [round(float(s), 4) for s in scores]
        }
        print(f"{name}: {scores.mean():.4f} (+/- {scores.std():.4f})")
        print(f"  Folds: {scores}")
    
    # Lưu kết quả
    import json
    os.makedirs("logs", exist_ok=True)
    with open("logs/cv_results.json", "w", encoding="utf-8") as f:
        json.dump(cv_results, f, ensure_ascii=False, indent=2)
    print("\nĐã lưu: logs/cv_results.json")
    
    return cv_results

if __name__ == "__main__":
    train_and_evaluate()
    cross_validate_models()
    