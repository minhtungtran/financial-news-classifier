"""
Fine-tune PhoBERT để phân loại sentiment tin tức tài chính.
"""
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Config
MODEL_NAME = "bert-base-multilingual-cased"
NUM_LABELS = 3
LABEL_MAP = {"positive": 0, "neutral": 1, "negative": 2}
LABEL_NAMES = ["positive", "neutral", "negative"]
EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NewsDataset(Dataset):
    """Dataset cho tin tức."""
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


def load_data():
    """Đọc data và chuyển label sang số."""
    with open("data/raw_news.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = [d["title"] + " " + d.get("description", "") for d in data]
    labels = [LABEL_MAP[d["label"]] for d in data]
    return texts, labels


def train():
    """Train PhoBERT."""
    print(f"Device: {DEVICE}")

    # 1. Load data
    texts, labels = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 2. Load tokenizer & model
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )
    model.to(DEVICE)

    # 3. Tạo DataLoader
    train_dataset = NewsDataset(X_train, y_train, tokenizer, MAX_LENGTH)
    test_dataset = NewsDataset(X_test, y_test, tokenizer, MAX_LENGTH)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # 4. Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # 5. Training loop
    train_losses = []
    train_accs = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch in train_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            label = batch['label'].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=label)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(outputs.logits, dim=1)
            correct += (preds == label).sum().item()
            total += label.size(0)

        avg_loss = total_loss / len(train_loader)
        acc = correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f} - Accuracy: {acc:.4f}")

    # 6. Evaluate
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            label = batch['label'].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    test_acc = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                   target_names=LABEL_NAMES, zero_division=0)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print(report)

    # 7. Lưu model
    os.makedirs("models/phobert", exist_ok=True)
    model.save_pretrained("models/phobert")
    tokenizer.save_pretrained("models/phobert")
    print("Đã lưu model: models/phobert/")

    # 8. Vẽ training curve
    plot_training_curve(train_losses, train_accs)

    return test_acc


def plot_training_curve(losses, accs):
    """Vẽ biểu đồ loss và accuracy qua các epoch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(range(1, len(losses)+1), losses, 'b-o')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')

    ax2.plot(range(1, len(accs)+1), accs, 'g-o')
    ax2.set_title('Training Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')

    plt.tight_layout()
    os.makedirs("logs", exist_ok=True)
    plt.savefig("logs/phobert_training_curve.png", dpi=150)
    print("Đã lưu: logs/phobert_training_curve.png")
    plt.close()


if __name__ == "__main__":
    train()