import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from google_play_scraper import reviews, Sort
from transformers import pipeline
from sqlalchemy import create_engine

db_password = os.environ["DB_PASSWORD"]
engine = create_engine(f"mysql+pymysql://root:{db_password}@db:3306/review_db?charset=utf8mb4")

# 1. 구글플레이에서 카카오톡 리뷰 100개 수집 (최신순)
result, _ = reviews("com.kakao.talk", lang="ko", country="kr", sort=Sort.NEWEST, count=100)
df = pd.DataFrame(result)[["score", "content"]]
df["app"] = "카카오톡"
print(f"수집한 리뷰: {len(df)}개")

# 2. AI 모델로 리뷰 본문 감성분석
classifier = pipeline("sentiment-analysis", model="tabularisai/multilingual-sentiment-analysis")
results = classifier(df["content"].tolist(), truncation=True)

label_map = {
    "Very Negative": "부정", "Negative": "부정",
    "Neutral": "중립",
    "Positive": "긍정", "Very Positive": "긍정",
}
df["sentiment"] = [label_map[r["label"]] for r in results]
df = df[["app", "score", "content", "sentiment"]]
print(df[["score", "sentiment"]].head())

# 3. MySQL에 적재
df.to_sql("reviews", con=engine, if_exists="append", index=False)
print(f"{len(df)}개 리뷰 적재 완료")