"""
Exploratory Data Analysis — phân tích khám phá dữ liệu tin tức tài chính.
"""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os
import re

# 1. Load data
with open("data/raw_news.json", "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)
print(f"Tổng số bài: {len(df)}")
print(f"\nCột: {list(df.columns)}")
print(f"\nPhân bổ nhãn:\n{df['label'].value_counts()}")
print(f"\nPhân bổ nguồn:\n{df['source'].value_counts()}")

os.makedirs("logs", exist_ok=True)

# 2. Biểu đồ phân bổ nhãn
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
label_counts = df['label'].value_counts()
colors = {'positive': '#4CAF50', 'neutral': '#2196F3', 'negative': '#F44336'}
bars = axes[0].bar(label_counts.index, label_counts.values,
                   color=[colors[l] for l in label_counts.index])
for bar, val in zip(bars, label_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 str(val), ha='center', fontsize=12, fontweight='bold')
axes[0].set_title('Phan bo nhan Sentiment', fontsize=14)
axes[0].set_ylabel('So bai')

# Pie chart
axes[1].pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%',
            colors=[colors[l] for l in label_counts.index], startangle=90)
axes[1].set_title('Ty le Sentiment', fontsize=14)

plt.tight_layout()
plt.savefig("logs/eda_label_distribution.png", dpi=150)
print("\nDa luu: logs/eda_label_distribution.png")
plt.close()

# 3. Phân bổ theo nguồn + nhãn
ct = pd.crosstab(df['source'], df['label'])
ct.plot(kind='bar', color=[colors.get(c, '#999') for c in ct.columns], figsize=(10, 5))
plt.title('Sentiment theo nguon tin')
plt.ylabel('So bai')
plt.xticks(rotation=0)
plt.legend(title='Sentiment')
plt.tight_layout()
plt.savefig("logs/eda_source_sentiment.png", dpi=150)
print("Da luu: logs/eda_source_sentiment.png")
plt.close()

# 4. Độ dài text
df['text'] = df['title'] + ' ' + df['description'].fillna('')
df['text_length'] = df['text'].apply(len)
df['word_count'] = df['text'].apply(lambda x: len(x.split()))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for label in ['positive', 'neutral', 'negative']:
    subset = df[df['label'] == label]
    axes[0].hist(subset['text_length'], bins=20, alpha=0.6, label=label, color=colors[label])
axes[0].set_title('Phan bo do dai text (ky tu)')
axes[0].set_xlabel('So ky tu')
axes[0].legend()

for label in ['positive', 'neutral', 'negative']:
    subset = df[df['label'] == label]
    axes[1].hist(subset['word_count'], bins=20, alpha=0.6, label=label, color=colors[label])
axes[1].set_title('Phan bo so tu')
axes[1].set_xlabel('So tu')
axes[1].legend()

plt.tight_layout()
plt.savefig("logs/eda_text_length.png", dpi=150)
print("Da luu: logs/eda_text_length.png")
plt.close()

# 5. Top từ xuất hiện nhiều nhất theo nhãn
def get_top_words(texts, n=15):
    stopwords_vi = {'và', 'của', 'cho', 'các', 'trong', 'với', 'được', 'có', 'là',
                    'này', 'đã', 'từ', 'một', 'để', 'theo', 'không', 'về', 'tại',
                    'trên', 'đến', 'năm', 'ngày', 'khi', 'cũng', 'như', 'sẽ',
                    'còn', 'hay', 'nhiều', 'đó', 'bị', 'do', 'vào', 'ra', 'lên'}
    all_words = []
    for text in texts:
        words = text.lower().split()
        words = [w for w in words if len(w) > 1 and w not in stopwords_vi]
        all_words.extend(words)
    return Counter(all_words).most_common(n)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for i, label in enumerate(['positive', 'neutral', 'negative']):
    subset = df[df['label'] == label]
    top_words = get_top_words(subset['text'])
    if top_words:
        words, counts = zip(*top_words)
        axes[i].barh(range(len(words)), counts, color=colors[label])
        axes[i].set_yticks(range(len(words)))
        axes[i].set_yticklabels(words)
        axes[i].invert_yaxis()
        axes[i].set_title(f'Top tu - {label}')

plt.tight_layout()
plt.savefig("logs/eda_top_words.png", dpi=150)
print("Da luu: logs/eda_top_words.png")
plt.close()

# 6. Thống kê tóm tắt
print(f"\n{'='*50}")
print("THONG KE TOM TAT")
print('='*50)
print(f"Tong so bai: {len(df)}")
print(f"So nguon: {df['source'].nunique()}")
print(f"Do dai text TB: {df['text_length'].mean():.0f} ky tu")
print(f"So tu TB: {df['word_count'].mean():.0f} tu")
print(f"Text ngan nhat: {df['text_length'].min()} ky tu")
print(f"Text dai nhat: {df['text_length'].max()} ky tu")