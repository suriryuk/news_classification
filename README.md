# 한국어 뉴스 카테고리 분류기 (Korean News Classifier)

## 프로젝트 개요
이 프로젝트는 자연어 처리(NLP) 모델을 활용하여 네이버 뉴스 기사를 카테고리별로 분류하는 시스템입니다. 강화된 크롤링 기능을 통해 네이버 뉴스 검색 결과를 수집하고, 수집된 데이터를 전처리한 후, BERT 기반의 딥러닝 모델을 훈련시켜 뉴스 카테고리를 예측합니다. 최종적으로 간단한 Flask 웹 애플리케이션을 통해 사용자로부터 뉴스 텍스트를 입력받아 실시간으로 카테고리를 예측할 수 있도록 구현되었습니다.

## 주요 기능
- **네이버 뉴스 크롤링 (BaseCrawler 기반)**: `src/crawler/naver_crawler.py`는 `BaseCrawler`를 상속받아 안정적인 HTTP 요청, 랜덤 지연, 재시도 로직을 포함합니다. 특정 키워드, 카테고리, 날짜 범위에 따라 네이버 뉴스 기사(제목, 본문, 링크 등)를 수집합니다.
- **텍스트 전처리**: `src/preprocessing/text_preprocessor.py`를 사용하여 수집된 뉴스 텍스트를 정제하고, `konlpy`를 활용해 형태소 분석 및 토큰화를 수행합니다. 전처리된 토큰 리스트는 `json.dumps()`를 통해 안전하게 저장 및 로드됩니다.
- **NLP 모델 학습 (BERT 기반)**: `src/models/bert_classifier.py`와 `src/models/trainer.py`를 통해 Hugging Face `transformers` 라이브러리의 한국어 BERT 모델(`klue/bert-base`)을 기반으로 뉴스 카테고리 분류 모델을 훈련합니다.
- **웹 애플리케이션 (Flask)**: Flask를 이용하여 간단한 웹 인터페이스를 제공하며, 사용자가 뉴스 텍스트를 입력하면 훈련된 모델이 해당 카테고리를 예측하여 보여줍니다.

## 프로젝트 구조
```
project/
│
├── config/                            # 설정 파일
│   └── settings.py                    # 환경 변수 및 경로 정의
│
├── data/                              # 데이터 저장소
│   ├── raw/                           # 원본 크롤링 데이터 (e.g., naver_news_raw_full.csv)
│   ├── processed/                     # 전처리된 데이터 (e.g., naver_news_preprocessed.csv, category_map.txt)
│   └── models/                        # 학습된 모델 및 토크나이저 (e.g., best_model_epoch_X)
│
├── src/                               # 소스 코드
│   ├── crawler/                       # 뉴스 크롤러 모듈
│   │   ├── base_crawler.py            # 크롤러 공통 인터페이스 및 기본 기능
│   │   └── naver_crawler.py           # 네이버 뉴스 전용 크롤러 구현
│   │
│   ├── preprocessing/                 # 데이터 전처리 모듈
│   │   ├── text_preprocessor.py       # 텍스트 클리닝, 토큰화, 데이터 분할
│   │   └── data_loader.py             # 데이터 로딩 및 PyTorch Dataset/DataLoader 생성
│   │
│   ├── analysis/                      # (추가 예정) 데이터 분석 및 시각화 모듈
│   │   ├── data_analyzer.py
│   │   └── visualizer.py
│   │
│   ├── models/                        # NLP 모델 정의 및 학습 모듈
│   │   ├── bert_classifier.py         # BERT 모델 래퍼 클래스 (저장/로드/예측)
│   │   └── trainer.py                 # 모델 훈련 및 검증 로직
│   │
│   └── utils/                         # 유틸리티 함수 및 모듈
│       ├── logger.py                  # 로깅 설정 유틸리티
│       └── helpers.py                 # (추가 예정)
│
├── scripts/                           # 실행 스크립트
│   ├── collect_data.py                # 데이터 수집
│   ├── preprocess_data.py             # 데이터 전처리
│   ├── train_model.py                 # 모델 훈련
│   ├── evaluate_model.py              # (추가 예정) 모델 평가
│   └── run_pipeline.py                # (추가 예정) 전체 파이프라인 실행
│
├── tests/                             # 테스트 코드 (예정)
│   ├── test_crawler.py
│   └── test_preprocessor.py
│
├── web_app/                           # 웹 애플리케이션
│   ├── app.py                         # Flask 엔트리포인트 및 예측 API
│   └── templates/
│       └── index.html                 # 뉴스 입력 및 결과 표시 UI
│
├── requirements.txt                   # 패키지 의존성 목록
├── setup.py                           # (추가 예정) 패키지 설치 설정
├── README.md                          # 프로젝트 설명 파일
└── .gitignore                         # Git 제외 파일 목록
```

## 설치 및 실행 방법

### 1. 환경 설정

**Python 설치**: Python 3.11 이상

**JDK 설치 (Konlpy 사용을 위해)**: `konlpy`를 사용하려면 Java Development Kit(JDK)가 필요

**가상 환경 설정**: Anaconda 사용

```bash
$ git clone https://github.com/suriryuk/news_classification.git
$ cd news_classification
$ pip install -r requirements.txt

# 크롤링 및 학습
$ python main.py --all

# 웹 앱 실행
$ python app.py
```

### 2. 사용법
```bash
# 1. 모드별로 사용
$ python main.py --collect # 크롤링
$ python main.py --preprocess # 데이터 전처리
$ python main.py --train # 학습

$ python main.py --skip-collect # 크롤링을 건너뛰고 나머지 실행
$ python main.py --skip-preprocess # 전처리를 건너뛰고 나머지 실행
$ python main.py --skip-train # 학습을 건너뛰고 나머지 실행
```