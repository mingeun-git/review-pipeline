FROM python:3.10-slim
WORKDIR /app

# torch는 CPU 전용 버전으로 설치 (용량이 작음)
RUN pip install --no-cache-dir torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 감성분석 모델을 빌드 때 미리 받아둠 (실행이 빨라짐)
RUN python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='tabularisai/multilingual-sentiment-analysis')"

COPY collect_data.py .
CMD ["python", "collect_data.py"]