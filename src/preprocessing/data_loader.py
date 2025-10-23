import pandas as pd
import os
import torch
import json
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_NAME, MAX_SEQ_LEN, BATCH_SIZE
from src.utils.logger import setup_logger

logger = setup_logger(__name__, 'data_loader.log')

class NewsDataset(Dataset):
    def __init__(self, texts: list, labels: list, tokenizer, max_seq_len: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        logger.debug(f"NewsDataset 초기화. 데이터 개수: {len(texts)}")

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        # BERT 토크나이저를 활용하여 텍스트 인코딩
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,        # [CLS], [SEP] 토큰 추가
            max_length=self.max_seq_len,    # 최대 시퀀스 길이
            return_token_type_ids=False,    # 토큰 타입 ID 반환 안 함
            padding='max_length',           # 최대 길이에 맞춰 패딩
            truncation=True,                # 최대 길이 초과 시 자르기
            return_attention_mask=True,     # 어텐션 마스크 반환
            return_tensors='pt'             # PyTorch 텐서로 반환
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class DataLoaderFactory:
    """
    데이터 로드
    PyTorch DataLoader를 생성
    """
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        logger.info(f"DataLoaderFactory 초기화. 토크나이저 로드: {MODEL_NAME}")

    def load_raw_data(self, filename: str = "naver_news_raw_full.csv") -> pd.DataFrame:
        """ CSV 데이터 로드 """
        file_path = os.path.join(RAW_DATA_DIR, filename)
        if not os.path.exists(file_path):
            logger.error(f"원본 데이터 파일이 없습니다: {file_path}")
            return pd.DataFrame()
        df = pd.read_csv(file_path, encoding='utf-8-sig')
        logger.info(f"원본 데이터 로드 완료: {len(df)}개 항목.")
        return df

    def load_processed_data(self, filename: str = "naver_news_preprocessed.csv") -> pd.DataFrame:
        """ 전처리된 CSV 데이터 로드 """
        file_path = os.path.join(PROCESSED_DATA_DIR, filename)
        if not os.path.exists(file_path):
            logger.error(f"전처리된 데이터 파일이 없습니다: {file_path}")
            return pd.DataFrame()

        df = pd.read_csv(file_path, encoding='utf-8-sig')

        # NaN 값 처리: 예를 들어 비어있는 경우 빈 리스트로 초기화
        df['tokenized_text'] = df['tokenized_text'].apply(
            lambda x: json.loads(x) if pd.notna(x) and isinstance(x, str) else []
        )

        logger.info(f"전처리된 데이터 로드 완료: {len(df)}개 항목.")
        return df

    def create_dataloaders(self, X_train: pd.Series, X_test: pd.Series, y_train: pd.Series, y_test: pd.Series, category_to_id_map: dict):
        """
        학습 및 테스트 DataLoader 생성
        """
        if not X_train.empty and not y_train.empty:
            # 라벨 문자열을 숫자로 매핑
            y_train_encoded = y_train.map(category_to_id_map)
            y_test_encoded = y_test.map(category_to_id_map)

            train_dataset = NewsDataset(
                texts=X_train.tolist(),
                labels=y_train_encoded.tolist(),
                tokenizer=self.tokenizer,
                max_seq_len=MAX_SEQ_LEN
            )

            test_dataset = NewsDataset(
                texts=X_test.tolist(),
                labels=y_test_encoded.tolist(),
                tokenizer=self.tokenizer,
                max_seq_len=MAX_SEQ_LEN
            )

            train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
            test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, num_workers=0)

            logger.info("DataLoader 생성 완료.")
            return train_dataloader, test_dataloader
        else:
            logger.error("데이터 로더를 생성하기 위한 데이터가 부족합니다.")
            return None, None