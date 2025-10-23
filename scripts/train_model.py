# korean_news_classifier/scripts/train_model.py

import os
import pandas as pd
import torch

from src.models.bert_classifier import BertClassifier
from src.models.trainer import ModelTrainer
from src.preprocessing.data_loader import DataLoaderFactory
from src.preprocessing.text_preprocessor import TextPreprocessor # split_dataset 사용
from src.utils.logger import setup_logger
from config.settings import MODELS_DIR, PROCESSED_DATA_DIR, NUM_LABELS as GLOBAL_NUM_LABELS # 전역 설정값

logger = setup_logger(__name__, 'train_model.log')

def run_train_model():
    """모델을 훈련하고 저장합니다."""
    
    # 1. 카테고리 매핑 정보 로드
    category_map_path = os.path.join(PROCESSED_DATA_DIR, "category_map.txt")
    if not os.path.exists(category_map_path):
        logger.error(f"카테고리 매핑 파일이 없습니다: {category_map_path}. 먼저 preprocess_data.py를 실행해주세요.")
        return
    
    category_to_id = {}
    with open(category_map_path, 'r', encoding='utf-8') as f:
        for line in f:
            cat, idx = line.strip().split(':')
            category_to_id[cat] = int(idx)
    
    # 실제 라벨 수 (category_map에서 동적으로 결정)
    num_actual_labels = len(category_to_id)
    if num_actual_labels == 0:
        logger.error("로드된 카테고리 매핑 정보가 없습니다. 훈련을 중단합니다.")
        return

    logger.info(f"로드된 카테고리 매핑: {category_to_id}, 실제 라벨 수: {num_actual_labels}")

    # 2. 전처리된 데이터 로드
    data_loader_factory = DataLoaderFactory()
    preprocessor = TextPreprocessor() 
    processed_df = data_loader_factory.load_processed_data(filename="naver_news_preprocessed.csv")
    
    if processed_df.empty:
        logger.error("훈련할 전처리 데이터가 없어 스크립트를 종료합니다. 먼저 preprocess_data.py를 실행해주세요.")
        return
    
    # 3. 데이터셋 분할 (train/test)
    # y는 문자열 형태의 카테고리 이름
    X_train, X_test, y_train, y_test = preprocessor.split_dataset(processed_df)

    if X_train is None or X_test is None or y_train is None or y_test is None:
        logger.error("데이터셋 분할 실패. 훈련을 중단합니다.")
        return

    # 4. DataLoader 생성
    # category_to_id_map을 사용하여 y_train, y_test (문자열 라벨)을 숫자 라벨로 변환
    train_dataloader, test_dataloader = data_loader_factory.create_dataloaders(
        X_train, X_test, y_train, y_test, category_to_id_map=category_to_id
    )

    if train_dataloader is None or test_dataloader is None:
        logger.error("DataLoader 생성 실패. 훈련을 중단합니다.")
        return

    # 5. 모델 초기화
    # 실제 라벨 수를 BertClassifier에 전달
    bert_classifier = BertClassifier(num_labels=num_actual_labels)
    trainer = ModelTrainer(bert_classifier)

    # 6. 모델 훈련
    logger.info("모델 훈련 시작...")
    # trainer.train()은 최적 모델 경로를 반환합니다.
    best_model_saved_path = trainer.train(train_dataloader, test_dataloader) 
    
    # 7. 최종 모델 평가
    if best_model_saved_path:
        logger.info(f"최고 성능 모델 ({best_model_saved_path}) 로드 후 평가 시작...")
        # 새로운 BertClassifier 인스턴스를 만들고, 저장된 모델을 로드하여 평가
        # (만약 훈련 중 저장된 모델이 평가 목적과 다르면 따로 로드해야 함)
        # 현재 trainer의 model은 마지막 epoch 모델이므로, best_model_saved_path의 모델을 명시적으로 다시 로드하는게 안전
        
        # 다시 모델 로드 및 평가
        final_classifier = BertClassifier(num_labels=num_actual_labels)
        final_classifier.load_model(best_model_saved_path)
        final_trainer = ModelTrainer(final_classifier) # 새로운 trainer 인스턴스
        
        final_trainer.evaluate(test_dataloader)
    else:
        logger.warning("훈련 중 저장된 최적 모델이 없습니다. 최종 평가를 건너뜜니다.")

    logger.info("모델 훈련 및 평가 스크립트 완료.")

if __name__ == "__main__":
    logger.info("모델 훈련 스크립트 시작...")
    run_train_model()
    logger.info("모델 훈련 스크립트 완료.")
