# korean_news_classifier/config/settings.py (업데이트)

import os

# 프로젝트 루트 디렉토리 설정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 데이터 저장 경로
DATA_DIR = os.path.join(BASE_DIR, 'data')
LOG_DIR = os.path.join(BASE_DIR, 'log')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(DATA_DIR, 'models')

# 크롤링 설정
# 특정 기사 조회용 (oid: 언론사ID, aid: 기사ID)
NAVER_NEWS_ARTICLE_URL = "https://news.naver.com/main/read.naver?mode=LSD&mid=shm&sid1={category_id}&oid={oid}&aid={aid}"
# 카테고리별 뉴스 목록을 가져올 URL (sid1: 카테고리ID)
NAVER_NEWS_CATEGORY_LIST_URL = "https://news.naver.com/main/list.naver?mode=LS2D&mid=shm&sid1={sid1}&date={date}&page={page}"
# 네이버 뉴스 검색 URL
NAVER_SEARCH_URL = "https://search.naver.com/search.naver?where=news&query={query}&start={start}"

# 네이버 뉴스 카테고리 ID (주요 카테고리 예시)
NAVER_CATEGORY_MAP = {
    "정치": "100",
    "경제": "101",
    "사회": "102",
    "생활/문화": "103",
    "세계": "104",
    "IT/과학": "105"
}

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

# 모델 설정
MODEL_NAME = "klue/bert-base" # 사용할 BERT 모델
NUM_LABELS = len(NAVER_CATEGORY_MAP) # 카테고리 수
BATCH_SIZE = 16
EPOCHS = 3
MAX_SEQ_LEN = 128
LEARNING_RATE = 2e-5

# 로깅 설정
LOG_LEVEL = "INFO" # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FILE = os.path.join(LOG_DIR, 'project.log')

# 디렉토리 생성
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)