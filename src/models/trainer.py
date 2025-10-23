# korean_news_classifier/src/models/trainer.py

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm
import numpy as np
import os

from config.settings import EPOCHS, LEARNING_RATE, MODELS_DIR
from src.models.bert_classifier import BertClassifier
from src.utils.logger import setup_logger

logger = setup_logger(__name__, 'model_trainer.log')

class ModelTrainer:
    """
    BERT 분류 모델의 훈련 및 평가를 담당하는 클래스입니다.
    """
    def __init__(self, model_classifier: BertClassifier):
        self.model_classifier = model_classifier
        self.model = model_classifier.model
        self.device = model_classifier.device
        self.optimizer = None
        self.scheduler = None
        self.logger = setup_logger(self.__class__.__name__, 'model_trainer.log')
        logger.info("ModelTrainer 초기화 완료.")

    def _train_epoch(self, data_loader, optimizer, scheduler):
        """한 에폭 동안 모델을 훈련합니다."""
        self.model.train() # 모델을 훈련 모드로 설정
        total_loss = 0
        correct_predictions = 0
        
        # tqdm으로 진행률 바 표시
        progress_bar = tqdm(data_loader, desc="Training", leave=False)

        for step, batch in enumerate(progress_bar):
            # 배치 데이터를 현재 디바이스로 이동
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # 모델 순전파 (forward pass)
            outputs = self.model(**batch)
            loss = outputs.loss # 손실 값
            logits = outputs.logits # 로짓 (분류 예측 결과)
            
            # 정확도 계산
            _, predicted = torch.max(logits, dim=1)
            correct_predictions += torch.sum(predicted == batch['labels']).item()
            total_loss += loss.item()

            loss.backward() # 역전파 (backward pass)
            # 기울기 클리핑 (Gradient Clipping) - 기울기 폭발 방지
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step() # 옵티마이저 스텝 (가중치 업데이트)
            scheduler.step() # 스케줄러 스텝 (학습률 조정)
            optimizer.zero_grad() # 다음 배치를 위해 기울기 초기화
            
            # 진행률 바에 현재 손실 표시
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(data_loader)
        accuracy = correct_predictions / (len(data_loader) * data_loader.batch_size) # 배치 사이즈가 균일하다는 가정
        return avg_loss, accuracy

    def _eval_model(self, data_loader):
        """모델을 평가합니다."""
        self.model.eval() # 모델을 평가 모드로 설정
        total_loss = 0
        correct_predictions = 0

        with torch.no_grad(): # 기울기 계산 비활성화
            for batch in tqdm(data_loader, desc="Evaluating", leave=False):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(**batch)
                loss = outputs.loss
                logits = outputs.logits

                _, predicted = torch.max(logits, dim=1)
                correct_predictions += torch.sum(predicted == batch['labels']).item()
                total_loss += loss.item()
        
        avg_loss = total_loss / len(data_loader)
        accuracy = correct_predictions / (len(data_loader) * data_loader.batch_size)
        return avg_loss, accuracy


    def train(self, train_dataloader, val_dataloader, num_epochs: int = EPOCHS) -> str:
        """
        모델 훈련을 시작합니다.
        :param train_dataloader: 학습 데이터 로더
        :param val_dataloader: 검증 데이터 로더 (모델 평가 및 최적 모델 저장 기준)
        :param num_epochs: 훈련 에폭 수
        :return: 가장 좋은 성능을 보인 모델이 저장된 경로
        """
        total_steps = len(train_dataloader) * num_epochs
        # 옵티마이저 설정 (AdamW는 BERT에 권장)
        self.optimizer = AdamW(self.model.parameters(), lr=LEARNING_RATE)
        # 학습률 스케줄러 설정 (선형 감소 스케줄러)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=0, # 워밍업 스텝 수 (선택 사항)
            num_training_steps=total_steps
        )
        
        best_accuracy = 0
        best_model_path = ""
        
        for epoch in range(num_epochs):
            logger.info(f"--- Epoch {epoch + 1}/{num_epochs} ---")
            train_loss, train_acc = self._train_epoch(train_dataloader, self.optimizer, self.scheduler)
            logger.info(f"Training Loss: {train_loss:.4f}, Training Accuracy: {train_acc:.4f}")

            val_loss, val_acc = self._eval_model(val_dataloader)
            logger.info(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}")

            # 검증 정확도가 개선되면 모델 저장
            if val_acc > best_accuracy:
                best_accuracy = val_acc
                current_model_save_path = os.path.join(MODELS_DIR, f"best_model_epoch_{epoch+1}")
                self.model_classifier.save_model(current_model_save_path)
                best_model_path = current_model_save_path
                logger.info(f"새로운 최적 모델 저장됨: {best_model_path} (Accuracy: {best_accuracy:.4f})")
            else:
                logger.info(f"검증 정확도 개선 없음. 현재 최적 정확도: {best_accuracy:.4f}")

        logger.info("모델 훈련 완료.")
        return best_model_path

    def evaluate(self, test_dataloader):
        """최종 테스트 데이터셋으로 모델을 평가합니다."""
        logger.info("최종 테스트 데이터셋으로 모델 평가 시작.")
        test_loss, test_acc = self._eval_model(test_dataloader)
        logger.info(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
        return test_loss, test_acc
