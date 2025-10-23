import logging
import os
from config.settings import LOG_LEVEL, LOG_FILE, LOG_DIR

def setup_logger(name: str, log_file: str = LOG_FILE, level: str = LOG_LEVEL):
    """
    지정된 이름으로 로거를 설정하고 반환
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 핸들러가 이미 추가되었는지 확인하여 중복 로깅 방지
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        # 콘솔 핸들러
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # 파일 핸들러
        file_handler = logging.FileHandler(os.path.join(LOG_DIR, log_file), encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger