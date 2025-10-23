# korean_news_classifier/scripts/collect_data.py

import os
import pandas as pd
from src.crawler.naver_crawler import NaverCrawler
from src.utils.logger import setup_logger
from config.settings import RAW_DATA_DIR, NAVER_CATEGORY_MAP

logger = setup_logger(__name__, 'collect_data.log')

def run_collect_data():
    """
    뉴스 데이터를 수집하고 CSV로 저장합니다.
    NAVER_CATEGORY_MAP에 정의된 카테고리들에 대해 지정된 기간 동안 데이터를 크롤링합니다.
    """
    crawler = NaverCrawler(delay_range=(1, 2)) # 요청 간 1~2초 랜덤 지연

    # 크롤링 설정: 각 카테고리에 대해 오늘부터 며칠 전까지, 하루당 몇 페이지를 크롤링할지
    # 테스트를 위해 작은 값으로 시작하는 것을 권장합니다.
    # 대량의 데이터를 수집하려면 days_to_look_back과 pages_per_day 값을 늘려야 합니다.
    categories_to_crawl = list(NAVER_CATEGORY_MAP.keys()) 
    days_to_look_back = 0 # 0은 오늘만, 1은 어제까지 (오늘 포함 총 2일)
    pages_per_day = 1 # 하루당 크롤링할 목록 페이지 수 (각 페이지에 보통 20개의 기사가 있습니다.)
    
    all_collected_news = []

    logger.info(f"총 {len(categories_to_crawl)}개 카테고리, {days_to_look_back + 1}일치, 일당 {pages_per_day} 페이지 크롤링 예정.")

    for category_name in categories_to_crawl:
        logger.info(f"\n--- '{category_name}' 카테고리 뉴스 크롤링 시작 ---")
        collected_articles = crawler.crawl_category(
            category=category_name, 
            days_ago=days_to_look_back, 
            pages_per_day=pages_per_day
        )
        all_collected_news.extend(collected_articles)
        logger.info(f"--- '{category_name}' 카테고리 크롤링 완료. 현재 총 {len(all_collected_news)}개 기사 수집 ---")

    if all_collected_news:
        output_file = os.path.join(RAW_DATA_DIR, "naver_news_raw_full.csv")
        # NaverCrawler의 save_data 메서드에서 중복 처리가 되므로 여기서는 추가 작업 불필요
        crawler.save_data(all_collected_news, filename="naver_news_raw_full.csv")
        logger.info(f"모든 수집된 뉴스 데이터가 {output_file}에 저장되었습니다.")
    else:
        logger.warning("수집된 뉴스 데이터가 없습니다.")

if __name__ == "__main__":
    logger.info("데이터 수집 스크립트 시작...")
    run_collect_data()
    logger.info("데이터 수집 스크립트 완료.")
