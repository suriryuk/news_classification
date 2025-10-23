# korean_news_classifier/main.py

import argparse
import sys
import os

# 현재 스크립트의 경로를 sys.path에 추가하여 다른 모듈을 임포트할 수 있도록 합니다.
# 이 설정이 없으면 루트 디렉토리에서 스크립트 실행 시 src/ 또는 scripts/ 모듈을 찾지 못할 수 있습니다.
# current_dir = os.path.dirname(os.path.abspath(__file__))
# if current_dir not in sys.path:
#     sys.path.append(current_dir)

# 각 스크립트 파일에 정의된 실행 함수들을 임포트합니다.
# 주의: 이 방식은 스크립트 파일 내부의 `if __name__ == "__main__"` 블록은 실행하지 않고
# 정의된 함수만 임포트하여 호출합니다.
from scripts.collect_data import run_collect_data
from scripts.preprocess_data import run_preprocess_data
from scripts.train_model import run_train_model
from src.utils.logger import setup_logger

# main.py를 위한 로거 설정
main_logger = setup_logger(__name__, 'main_pipeline.log')

def main():
    """
    NLP 모델을 활용한 뉴스 카테고리 분류 프로젝트의 전체 파이프라인을 실행합니다.
    명령줄 인자를 통해 특정 단계만 실행하거나, 특정 단계를 건너뛸 수 있습니다.
    """
    parser = argparse.ArgumentParser(description="Korean News Classifier Project Pipeline")
    parser.add_argument('--collect', action='store_true', help="데이터 수집 단계만 실행합니다.")
    parser.add_argument('--preprocess', action='store_true', help="데이터 전처리 단계만 실행합니다.")
    parser.add_argument('--train', action='store_true', help="모델 훈련 단계만 실행합니다.")
    parser.add_argument('--all', action='store_true', help="모든 단계(수집, 전처리, 훈련)를 실행합니다. (기본 동작)")
    parser.add_argument('--skip-collect', action='store_true', help="--all 또는 단계별 실행 시 데이터 수집 단계를 건너뜁니다.")
    parser.add_argument('--skip-preprocess', action='store_true', help="--all 또는 단계별 실행 시 데이터 전처리 단계를 건너뜁니다.")
    parser.add_argument('--skip-train', action='store_true', help="--all 또는 단계별 실행 시 모델 훈련 단계를 건너뜁니다.")

    args = parser.parse_args()

    # 아무런 인자도 주어지지 않으면 기본적으로 --all과 동일하게 동작합니다.
    run_all_default = not (args.collect or args.preprocess or args.train or args.all)
    run_all = args.all or run_all_default

    main_logger.info("=== 프로젝트 파이프라인 실행 시작 ===")

    # 데이터 수집 단계
    if (run_all and not args.skip_collect) or (args.collect and not args.skip_collect):
        main_logger.info("\n--- 데이터 수집 단계 시작 ---")
        try:
            run_collect_data()
            main_logger.info("--- 데이터 수집 단계 완료 ---")
        except Exception as e:
            main_logger.error(f"데이터 수집 중 치명적인 오류 발생: {e}. 파이프라인을 중단합니다.")
            sys.exit(1)
    else:
        main_logger.info("\n--- 데이터 수집 단계 건너뛰기 ---")

    # 데이터 전처리 단계
    if (run_all and not args.skip_preprocess) or (args.preprocess and not args.skip_preprocess):
        main_logger.info("\n--- 데이터 전처리 단계 시작 ---")
        try:
            run_preprocess_data()
            main_logger.info("--- 데이터 전처리 단계 완료 ---")
        except Exception as e:
            main_logger.error(f"데이터 전처리 중 치명적인 오류 발생: {e}. 파이프라인을 중단합니다.")
            sys.exit(1)
    else:
        main_logger.info("\n--- 데이터 전처리 단계 건너뛰기 ---")

    # 모델 훈련 단계
    if (run_all and not args.skip_train) or (args.train and not args.skip_train):
        main_logger.info("\n--- 모델 훈련 단계 시작 ---")
        try:
            run_train_model()
            main_logger.info("--- 모델 훈련 단계 완료 ---")
        except Exception as e:
            main_logger.error(f"모델 훈련 중 치명적인 오류 발생: {e}. 파이프라인을 중단합니다.")
            sys.exit(1)
    else:
        main_logger.info("\n--- 모델 훈련 단계 건너뛰기 ---")
        
    main_logger.info("\n=== 프로젝트 파이프라인 실행 완료 ===")

if __name__ == "__main__":
    main()
