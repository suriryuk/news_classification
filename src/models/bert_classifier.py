import os
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from config.settings import MODEL_NAME, MAX_SEQ_LEN
from src.utils.logger import setup_logger

logger = setup_logger(__name__, 'bert_classifier.log')

class BertClassifier:
    """
    Hugging Face Transformers 라이브러리를 사용하여 BERT 기반 분류 모델을 구현합니다.
    """
    def __init__(self, model_name: str = MODEL_NAME, num_labels: int = None):
        if num_labels is None:
            logger.error("BertClassifier 초기화 시 num_labels 인자가 필요합니다.")
            raise ValueError("num_labels must be provided.")
            
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # num_labels 인자를 통해 분류할 카테고리 수를 모델에 전달
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        logger.info(f"BertClassifier 초기화 완료. 모델: {model_name}, num_labels: {num_labels}, 디바이스: {self.device}")

    def save_model(self, path: str):
        """
        모델과 토크나이저를 지정된 경로에 저장합니다.
        :param path: 모델과 토크나이저를 저장할 디렉토리 경로
        """
        try:
            os.makedirs(path, exist_ok=True)
            self.model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
            logger.info(f"모델과 토크나이저가 다음 경로에 성공적으로 저장되었습니다: {path}")
        except Exception as e:
            logger.error(f"모델 저장 중 에러 발생: {e}")

    def load_model(self, path: str):
        """
        지정된 경로에서 모델과 토크나이저를 로드합니다.
        :param path: 모델과 토크나이저가 저장된 디렉토리 경로
        """
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            # from_pretrained 시 num_labels를 지정하지 않으면, 저장된 config에서 가져옴
            self.model = AutoModelForSequenceClassification.from_pretrained(path)
            self.model.to(self.device)
            logger.info(f"모델과 토크나이저가 다음 경로에서 성공적으로 로드되었습니다: {path}")
        except Exception as e:
            logger.error(f"모델 로드 중 에러 발생: {e}. 경로 확인: {path}")
            raise # 로드 실패 시 예외를 다시 발생시켜 상위 호출자에게 알림

    def predict(self, text: str):
        """
        단일 텍스트에 대한 카테고리를 예측합니다.
        :param text: 예측할 뉴스 텍스트 (문자열)
        :return: 예측된 카테고리 ID (정수)
        """
        self.model.eval() # 모델을 평가 모드로 설정
        
        # 텍스트 인코딩
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=MAX_SEQ_LEN,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt', # PyTorch 텐서로 반환
        )

        # 텐서를 모델이 있는 디바이스로 이동
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        with torch.no_grad(): # 기울기 계산 비활성화 (메모리 절약 및 속도 향상)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits # 모델 출력 (로짓)
            _, predicted_class = torch.max(logits, dim=1) # 가장 높은 로짓 값의 인덱스 (예측 카테고리 ID)

        return predicted_class.item() # 예측된 클래스 ID를 파이썬 정수로 반환