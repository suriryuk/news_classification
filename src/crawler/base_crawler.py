from abc import ABC, abstractmethod
import requests
import time
import random
from typing import List, Dict, Optional
from src.utils.logger import setup_logger

class BaseCrawler(ABC):
    """
    Crawler Class
    """
    def __init__(self, delay_range: tuple = (1, 3)):
        self.logger = setup_logger(self.__class__.__name__, 'crawler.log')
        self.delay_range = delay_range
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

    def _random_delay(self):
        """
        랜덤 지연
        """
        delay = random.uniform(*self.delay_range)
        time.sleep(delay)
        # self.logger.debug(f"랜덤 지연: {delay:.2f}초") # 디버깅 필요 시 활성화

    def _safe_request(self, url: str, retries: int = 3, timeout: int = 30) -> Optional[requests.Response]:
        """
        안정적으로 HTTP 요청하기
        """
        for attempt in range(retries):
            try:
                response = self.session.get(url, timeout = timeout)
                response.raise_for_status()
                return response
            except Exception as e:
                self.logger.warning(f"요청 실패 (시도 {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    self.logger.error(f"최대 재시도 횟수 초과. 요청 실패: {url}")
        return None

    @abstractmethod
    def get_article_links(self, **kwargs) -> List[str]:
        """ 기사 링크 수집 """
        pass

    @abstractmethod
    def extract_article_content(self, url: str) -> Optional[Dict]:
        """ 기사 내용 추출 """
        pass

    @abstractmethod
    def crawl_category(self, category: str, **kwargs) -> List[Dict]:
        """ 카테고리별 크롤링 """
        pass