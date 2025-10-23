# korean_news_classifier/scripts/preprocess_data.py

import pandas as pd
import os
import json # json 모듈 추가
from src.preprocessing.text_preprocessor import TextPreprocessor
from src.preprocessing.data_loader import DataLoaderFactory
from src.utils.logger import setup_logger
from config.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR

logger = setup_logger(__name__, 'preprocess_data.log')

def run_preprocess_data():
    """
    원본 데이터를 로드하고 전처리하여 저장합니다.
    뉴스 제목과 본문을 결합하여 전체 텍스트를 만들고, 이를 기반으로 전처리 및 토큰화를 수행합니다.
    """
    data_loader_factory = DataLoaderFactory()
    preprocessor = TextPreprocessor()

    # 1. 원본 데이터 로드 (collect_data.py에서 저장한 파일명)
    raw_df = data_loader_factory.load_raw_data(filename="naver_news_raw_full.csv")
    if raw_df.empty:
        logger.error("전처리할 원본 데이터가 없어 스크립트를 종료합니다. 먼저 collect_data.py를 실행해주세요.")
        return
    
    # 2. 텍스트 결합 (제목 + 본문)
    # NaN 값은 빈 문자열로 처리하여 결합 시 오류 방지
    raw_df['full_text'] = raw_df['title'].fillna('') + " " + raw_df['content'].fillna('')
    raw_df['full_text'] = raw_df['full_text'].str.strip() # 앞뒤 공백 제거
    
    # 유효한 텍스트와 카테고리만 필터링 (텍스트가 비어있거나 카테고리가 없는 경우 제외)
    raw_df = raw_df[(raw_df['full_text'] != '') & (raw_df['category'].notna())]
    if raw_df.empty:
        logger.error("유효한 텍스트 또는 카테고리를 가진 데이터가 없습니다. 전처리를 중단합니다.")
        return

    # 3. 전처리 및 토큰화
    # text_column='full_text', target_column='category'로 TextPreprocessor 호출
    processed_df = preprocessor.preprocess_dataframe(
        raw_df, 
        text_column='full_text', 
        target_column='category'
    )
    
    # NaN 값이 있거나 (예: 카테고리 없는 경우) 중복 제거 후 다시 처리
    processed_df.dropna(subset=['category'], inplace=True)
    processed_df.drop_duplicates(subset=['cleaned_text'], inplace=True) # 전처리된 텍스트 기준 중복 제거
    
    if processed_df.empty:
        logger.error("전처리 및 중복 제거 후 유효한 데이터가 남아있지 않습니다.")
        return

    # 4. 라벨을 숫자로 매핑 (category_to_id, id_to_category 생성)
    # 고유한 카테고리 목록을 가져옵니다.
    unique_categories = processed_df['category'].unique().tolist()
    # 순서가 보장되는 딕셔너리를 사용하여 라벨 ID 할당 (매 실행 시 동일한 ID가 할당되도록)
    unique_categories.sort() # 정렬하여 재현성 확보
    category_to_id = {cat: i for i, cat in enumerate(unique_categories)}
    id_to_category = {i: cat for cat, i in category_to_id.items()}
    logger.info(f"카테고리 매핑: {category_to_id}")

    processed_df['category_id'] = processed_df['category'].map(category_to_id)
    
    # 5. 전처리된 데이터 저장
    # 'tokenized_text'는 리스트 형태이므로, CSV 저장 시 json.dumps를 사용하여 문자열로 변환
    processed_df['tokenized_text_json'] = processed_df['tokenized_text'].apply(lambda x: json.dumps(x, ensure_ascii=False))
    
    processed_output_path = os.path.join(PROCESSED_DATA_DIR, "naver_news_preprocessed.csv")
    # 'tokenized_text_json' 컬럼을 저장하고 로드할 때는 이를 사용
    processed_df[['tokenized_text_json', 'category_id', 'category']].rename(columns={'tokenized_text_json': 'tokenized_text'}).to_csv(processed_output_path, index=False, encoding='utf-8-sig')
    logger.info(f"전처리된 데이터가 {processed_output_path}에 저장되었습니다. 총 {len(processed_df)}개 항목.")
    
    # 6. 카테고리 맵 정보 저장 (모델 예측 후 디코딩 시 필요)
    category_map_path = os.path.join(PROCESSED_DATA_DIR, "category_map.txt")
    with open(category_map_path, 'w', encoding='utf-8') as f:
        for cat, idx in category_to_id.items():
            f.write(f"{cat}:{idx}\n")
    logger.info(f"카테고리 매핑 정보가 {category_map_path}에 저장되었습니다.")


if __name__ == "__main__":
    logger.info("데이터 전처리 스크립트 시작...")
    run_preprocess_data()
    logger.info("데이터 전처리 스크립트 완료.")
