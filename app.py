# korean_news_classifier/web_app/app.py

from flask import Flask, render_template, request, jsonify
import os
import torch

from src.models.bert_classifier import BertClassifier
from config.settings import MODELS_DIR, PROCESSED_DATA_DIR
from src.utils.logger import setup_logger

logger = setup_logger(__name__, 'web_app.log')

app = Flask(__name__)

# 전역 변수로 모델 로드 (앱 시작 시 한 번만 로드)
classifier: BertClassifier = None
id_to_category: dict = {}
category_to_id: dict = {}
num_labels: int = 0
MODEL_LOAD_SUCCESS = False

def load_classifier_and_map():
    """애플리케이션 시작 시 분류 모델과 카테고리 매핑 정보를 로드합니다."""
    global classifier, id_to_category, category_to_id, num_labels, MODEL_LOAD_SUCCESS
    
    # 1. 카테고리 매핑 정보 로드
    category_map_path = os.path.join(PROCESSED_DATA_DIR, "category_map.txt")
    if not os.path.exists(category_map_path):
        logger.error(f"카테고리 매핑 파일이 없습니다: {category_map_path}. 모델 로드 실패.")
        MODEL_LOAD_SUCCESS = False
        return
    
    # 딕셔너리에 매핑 정보 로드
    temp_category_to_id = {}
    with open(category_map_path, 'r', encoding='utf-8') as f:
        for line in f:
            cat, idx = line.strip().split(':')
            temp_category_to_id[cat] = int(idx)
    
    category_to_id = temp_category_to_id
    id_to_category = {idx: cat for cat, idx in category_to_id.items()}
    num_labels = len(id_to_category)

    if num_labels == 0:
        logger.error("로드된 카테고리 매핑 정보가 없습니다. 모델 로드 실패.")
        MODEL_LOAD_SUCCESS = False
        return

    # 2. 저장된 모델 로드 (가장 최근에 저장된 best 모델을 가정)
    # 실제로는 ModelTrainer에서 반환된 경로를 아는 것이 이상적
    # 여기서는 MODELS_DIR 내에서 'best_model_epoch_'로 시작하는 가장 최신/가장 좋은 모델을 찾아야 합니다.
    # 단순화를 위해 일단 'best_model_epoch_X'와 같은 특정 이름을 사용하고,
    # 실제 환경에서는 `train_model.py`가 저장한 최종 모델 경로를 어딘가에 기록하여 가져와야 합니다.
    
    model_dirs = [d for d in os.listdir(MODELS_DIR) if os.path.isdir(os.path.join(MODELS_DIR, d)) and d.startswith('best_model_epoch_')]
    model_dirs.sort(reverse=True) # 최신 또는 높은 에폭 번호를 가진 모델부터 정렬 (필요에 따라 정렬 기준 변경)

    best_model_path_found = None
    if model_dirs:
        # 가장 최근/높은 에폭 번호를 가진 모델을 선택 (가장 마지막에 저장된)
        best_model_path_found = os.path.join(MODELS_DIR, model_dirs[0])
        logger.info(f"다음 경로에서 최적 모델을 찾았습니다: {best_model_path_found}")
    else:
        logger.warning(f"'{MODELS_DIR}'에서 'best_model_epoch_' 패턴을 가진 모델 디렉토리를 찾을 수 없습니다.")
        MODEL_LOAD_SUCCESS = False
        return

    if not os.path.exists(best_model_path_found):
        logger.error(f"모델 경로가 존재하지 않습니다: {best_model_path_found}. train_model.py를 먼저 실행하여 모델을 훈련하고 저장해주세요.")
        MODEL_LOAD_SUCCESS = False
        return
    
    try:
        classifier = BertClassifier(num_labels=num_labels) # 로드 시에는 num_labels 인자가 없어도 되지만, 명시적 초기화를 위해 사용
        classifier.load_model(best_model_path_found)
        logger.info("분류 모델 및 카테고리 맵 로드 완료.")
        MODEL_LOAD_SUCCESS = True
    except Exception as e:
        logger.error(f"모델 로드 중 예외 발생: {e}")
        classifier = None
        MODEL_LOAD_SUCCESS = False

def initialize():
    """애플리케이션 시작 전 모델 로드 및 초기화."""
    logger.info("웹 애플리케이션 초기화 시작...")
    load_classifier_and_map()
    if not MODEL_LOAD_SUCCESS:
        logger.critical("웹 애플리케이션 초기화 실패: 모델 또는 카테고리 맵 로드에 실패했습니다. 서비스가 정상 작동하지 않을 수 있습니다.")
    else:
        logger.info("웹 애플리케이션 초기화 완료.")

app.before_request(initialize)

@app.route('/')
def index():
    return render_template('index.html', model_loaded=MODEL_LOAD_SUCCESS)

@app.route('/predict', methods=['POST'])
def predict():
    if not MODEL_LOAD_SUCCESS or classifier is None:
        logger.error("예측 요청이 들어왔으나 모델이 로드되지 않았습니다.")
        return jsonify({'error': '모델이 로드되지 않았습니다. 관리자에게 문의해주세요.'}), 500
    
    text = request.form.get('news_text')
    if not text:
        return jsonify({'error': '분석할 텍스트를 입력해주세요.'}), 400
    
    try:
        predicted_id = classifier.predict(text)
        predicted_category = id_to_category.get(predicted_id, "알 수 없는 카테고리")
        
        logger.info(f"입력 텍스트: '{text[:50]}...' -> 예측 카테고리 ID: {predicted_id}, 이름: '{predicted_category}'")
        return jsonify({
            'input_text': text,
            'predicted_category_id': predicted_id,
            'predicted_category_name': predicted_category
        })
    except Exception as e:
        logger.error(f"예측 중 에러 발생: {e}")
        return jsonify({'error': f'예측 중 오류가 발생했습니다: {e}'}), 500

if __name__ == '__main__':
    # Flask 개발 서버 실행
    # debug=True는 개발용이며, 운영 환경에서는 False로 설정해야 합니다.
    app.run(debug=True, host='0.0.0.0', port=5000)
