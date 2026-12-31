"""
Thu thập tin tức tài chính từ VnExpress RSS và gán nhãn sentiment tự động.
"""
import requests
import xml.etree.ElementTree as ET
import re
import json
import os
from datetime import datetime


RSS_FEEDS = [
    {"name": "vnexpress_kinh_doanh", "url": "https://vnexpress.net/rss/kinh-doanh.rss"},
    {"name": "vneconomy_taichinh", "url": "https://vneconomy.vn/tai-chinh.rss"},
]

# Từ khóa để gán nhãn sentiment đơn giản
POSITIVE_KEYWORDS = [
    "tăng", "lợi nhuận", "tăng trưởng", "khởi sắc", "phục hồi",
    "kỷ lục", "bứt phá", "lạc quan", "thặng dư", "vượt",
    "cải thiện", "thuận lợi", "tích cực", "thăng", "đột phá"
]

NEGATIVE_KEYWORDS = [
    "giảm", "sụt", "lỗ", "khó khăn", "suy giảm",
    "rủi ro", "cảnh báo", "nợ xấu", "phá sản", "thua lỗ",
    "đổ vỡ", "khủng hoảng", "bất ổn", "tuột", "thâm hụt"
]


def clean_html(text):
    """Xóa HTML tags khỏi text."""
    return re.sub(r'<[^>]+>', '', text).strip()


def simple_label(title, description=""):
    """
    Gán nhãn sentiment dựa trên từ khóa.
    Returns: 'positive', 'negative', hoặc 'neutral'
    """
    text = (title + " " + description).lower()
    
    pos_count = sum(1 for kw in POSITIVE_KEYWORDS if kw in text)
    neg_count = sum(1 for kw in NEGATIVE_KEYWORDS if kw in text)
    
    if pos_count > neg_count:
        return "positive"
    elif neg_count > pos_count:
        return "negative"
    else:
        return "neutral"


def crawl_rss(feed_name, feed_url):
    """Crawl 1 RSS feed, trả về list các bài báo."""
    articles = []
    try:
        resp = requests.get(feed_url, timeout=15)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        
        for item in root.findall('.//item'):
            title = item.findtext('title', '').strip()
            description = clean_html(item.findtext('description', ''))
            link = item.findtext('link', '').strip()
            pub_date = item.findtext('pubDate', '').strip()
            
            if not title:
                continue
            
            label = simple_label(title, description)
            
            articles.append({
                "title": title,
                "description": description,
                "link": link,
                "pub_date": pub_date,
                "source": feed_name,
                "label": label,
                "crawled_at": datetime.now().isoformat()
            })
        
        print(f"[{feed_name}] Crawl được {len(articles)} bài")
    except Exception as e:
        print(f"[{feed_name}] Lỗi: {e}")
    
    return articles


def crawl_all():
    """Crawl tất cả RSS feeds và lưu vào data/raw_news.json"""
    all_articles = []
    
    for feed in RSS_FEEDS:
        articles = crawl_rss(feed["name"], feed["url"])
        all_articles.extend(articles)
    
    # Lưu file
    os.makedirs("data", exist_ok=True)
    output_path = "data/raw_news.json"
    
    # Nếu file đã có, đọc và gộp (tránh trùng theo link)
    existing = []
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    
    existing_links = {a["link"] for a in existing}
    new_articles = [a for a in all_articles if a["link"] not in existing_links]
    
    combined = existing + new_articles
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    
    print(f"\nTổng: {len(combined)} bài ({len(new_articles)} bài mới)")
    
    # Thống kê nhãn
    labels = {}
    for a in combined:
        labels[a["label"]] = labels.get(a["label"], 0) + 1
    print(f"Phân bổ nhãn: {labels}")
    
    return combined


if __name__ == "__main__":
    crawl_all()