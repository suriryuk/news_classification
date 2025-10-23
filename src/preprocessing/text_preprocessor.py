import re
import pandas as pd
from konlpy.tag import Okt
from sklearn.model_selection import train_test_split
import os

from config.settings import PROCESSED_DATA_DIR
from src.utils.logger import setup_logger

logger = setup_logger(__name__, 'text_preprocessor.log')

class TextPreprocessor:
    """
    뉴스 텍스트 데이터 정제 및 전처리
    """
    def __init__(self):
        try:
            self.okt = Okt()
            logger.info('TextPreprocessor 초기화. Okt 형태소 분석기 로드')
        except Exception as e:
            logger.error(f"Okt 형태소 분석기 로드 실패. konlpy 또는 JDK 설치를 확인해주세요: {e}")
            self.okt = None

    def clean_text(self, text: str) -> str:
        """
        불필요한 문자(특수문자, 숫자, 웹 주소 등) 제거
        """
        text = str(text)
        text = re.sub(r'https?://\S+|www\.\S+', '', text) # URL 제거
        text = re.sub(r'[^가-힣a-zA-Z\s]', '', text) # 한글, 영어, 공백만 남기기 (숫자는 일단 제거)
        text = re.sub(r'\s+', ' ', text).strip() # 여러 공백 하나로 줄이기
        return text
    
    def tokenize_text(self, text: str) -> list:
        """
        텍스트를 형태소 단위로 토큰화, 불용어 처리
        """
        if self.okt is None:
            logger.warning("Okt 형태소 분석기가 로드되지 않아 토큰화를 건너뜁니다.")
            return []
        
        # stem=True로 하여 명사, 동사, 형용사 위주로 추출
        tokens = self.okt.morphs(text, stem=True)

        return tokens

    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str, target_column: str) -> pd.DataFrame:
        """
        DataFrame의 텍스트 컬럼 전처리
        """
        logger.info(f"데이터프레임 전처리 시작. 텍스트 컬럼: '{text_column}'")
        if text_column not in df.columns or target_column not in df.columns:
            logger.error(f"'{text_column}' 또는 '{target_column}' 컬럼이 데이터프레임에 없습니다.")
            return pd.DataFrame()
        
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        df['tokenized_text'] = df['cleaned_text'].apply(self.tokenize_text)
        logger.info("텍스트 클리닝 및 토큰화 완료.")

        return df[['cleaned_text', 'tokenized_text', target_column]].rename(columns={target_column: 'category'})

    def split_dataset(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 2025):
        """
        전처리된 데이터셋 분할
        """
        if 'tokenized_text' not in df.columns or 'category' not in df.columns:
            logger.error("'tokenized_text' 또는 'category' 컬럼이 데이터프레임에 없어 분할할 수 없습니다.")
            return None, None, None, None

        X = df['tokenized_text'].apply(lambda x: ' '.join(x) if isinstance(x, list) else x)
        y = df['category']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        logger.info(f"데이터셋 분할 완료: 학습 세트 {len(X_train)}개, 테스트 세트 {len(X_test)}개.")
        return X_train, X_test, y_train, y_test