from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
import os
import re

from src.crawler.base_crawler import BaseCrawler
from config.settings import (
    NAVER_NEWS_CATEGORY_LIST_URL, NAVER_NEWS_ARTICLE_URL, NAVER_CATEGORY_MAP, RAW_DATA_DIR
)
from src.utils.logger import setup_logger

class NaverCrawler(BaseCrawler):
    def __init__(self, delay_range: tuple = (1, 3)):
        super().__init__(delay_range=delay_range)
        self.logger = setup_logger(self.__class__.__name__, 'naver_crawler.log')
        self.logger.info('NaverCrawler 초기화 완료')

    def get_article_links(self, category: str, date: str = None, pages: int = 1) -> List[str]:
        """ 뉴스 링크 수집 """
        if category not in NAVER_CATEGORY_MAP:
            self.logger.warning(f'알 수 없는 카테고리: {category}. 정의된 카테고리 맵을 확인해주세요.')
            return []
        
        category_id = NAVER_CATEGORY_MAP[category]
        target_date = date if date else datetime.now().strftime('%Y%m%d')
        article_links = set() # 중복 방지를 위해 집합 사용

        self.logger.info(f"카테고리 '{category}' (ID: {category_id}), 날짜 '{target_date}'의 기사 링크 수집 시작")

        for page in range(1, pages + 1):
            url = NAVER_NEWS_CATEGORY_LIST_URL.format(sid1=category_id, date=target_date, page=page)
            self.logger.info(f'카테고리 목록 크롤링: {url}')
            response = self._safe_request(url)

            if response:
                soup = BeautifulSoup(response.text, 'html.parser')

                # 클래스 이름이 'nclicks('로 시작하는 모든 a 태그 선택
                news_link_tags = soup.find_all('a', class_=re.compile(r'^nclicks\(.*2ndcont\)$'))

                if not news_link_tags:
                    self.logger.warning(f"페이지 {page}에서 'nclicks(' 클래스를 가진 링크를 찾을 수 없습니다: {url}")
                    continue

                for link_tag in news_link_tags:
                    link = link_tag.get('href')
                    if link:
                        article_links.add(link)
                
                self.logger.info(f'페이지 {page}에서 {len(news_link_tags)}개의 링크 후보를 찾았습니다. 현재까지 총 {len(article_links)}개 수집')
                self._random_delay()
            else:
                self.logger.error(f'카테고리 목록 URL 응답 실패 : {url}')
                break
        
        self.logger.info(f"카테고리 '{category}'에서 총 {len(article_links)}개의 기사 링크 수집 완료")
        return article_links

    def extract_article_content(self, url: str) -> Optional[Dict]:
        """ 기사 내용 추출 """
        self.logger.info(f'기사 내용 추출 시작: {url}')
        response = self._safe_request(url)

        if response:
            soup = BeautifulSoup(response.text, 'html.parser')

            title_tag = soup.select_one('#title_area span')
            article_body_tag = soup.select_one('#dic_area')
            date_tag = soup.select_one('.media_end_head_info_datestamp_time._ARTICLE_DATE_TIME')
            publisher_tag = soup.select_one('.media_end_head_top_logo img')

            title = title_tag.get_text(strip=True) if title_tag else "제목 없음"
            content = article_body_tag.get_text(strip=True).replace('\n', '').replace('\\n', ' ') if article_body_tag else "본문 없음"
            published_date = date_tag.get('data-date-time') if date_tag else "날짜 없음"
            publisher = publisher_tag.get('alt') if publisher_tag else "언론사 없음"

            # 불필요한 내용 제거
            content = re.sub(r'\[.*?\]', '', content) # 대괄호 안 내용
            content = re.sub(r'\(.*?=.*?@.*?\)', '', content) # 괄호 안 이메일
            content = re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,4}', '', content) # 이메일
            content = re.sub(r'\(사진=.*?\)|\(연합뉴스\)|\(뉴시스\)|저작권자\(c\)연합뉴스\.\s*무단전재-재배포금지', '', content) # 사진 정보 등
            content = re.sub(r'ⓒ.*?일보', '', content) # 언론사 저작권 표시

            # 뉴스 고유 ID 추출 (oid = 언론사ID, aid = 기사ID)
            oid_match = re.search(r'oid=(\d+)', url)
            aid_match = re.search(r'aid=(\d+)', url)

            oid = oid_match.group(1) if oid_match else ""
            aid = aid_match.group(1) if aid_match else ""

            self.logger.info(f"기사 추출 완료: 제목 '{title[:30]}...', 언론사 '{publisher}', 발행일 '{published_date}'")
            return {
                'url': url,
                'title': title,
                'content': content,
                'published_date': published_date,
                'publisher': publisher,
                'oid': oid,
                'aid': aid
            }
        else:
            self.logger.error(f'기사 URL 응답 실패: {url}')
            return None

    def crawl_category(self, category: str, days_ago: int = 0, pages_per_day: int = 1) -> List[Dict]:
        """ 특정 기간 동안의 뉴스 기사 크롤링 """
        all_articles = []
        collected_urls = set()

        for i in range(days_ago + 1):
            target_date = (datetime.now() - timedelta(days=i)).strftime('%Y%m%d')
            self.logger.info(f"=== '{category}' 카테고리, 날짜: {target_date} 크롤링 시작 ===")

            article_links = self.get_article_links(category=category, date=target_date, pages=pages_per_day)
            print(article_links)
            for link in article_links:
                if link not in collected_urls: # 이미 크롤링된 url이 아니라면 크롤링 진행
                    article_data = self.extract_article_content(link)
                    if article_data:
                        article_data['category'] = category # 카테고리 정보 추가
                        all_articles.append(article_data)
                        collected_urls.add(link)
                    self._random_delay()
            self.logger.info(f"=== 날짜: {target_date} 크롤링 완료. 현재까지 총 {len(all_articles)}개 기사 수집 ===")
        self.logger.info(f"'{category}' 카테고리 총 {len(all_articles)}개의 기사 크롤링 완료.")
        return all_articles

    def save_data(self, data: list, filename: str = "naver_news_raw.csv"):
        """ 크롤링된 데이터를 CSV 파일로 저장 """
        if not data:
            self.logger.warning("저장할 데이터가 없습니다")
            return
        
        df = pd.DataFrame(data)
        file_path = os.path.join(RAW_DATA_DIR, filename)

        # 파일이 이미 존재하면 기존 데이터에 추가
        if os.path.exists(file_path):
            existing_df = pd.read_csv(file_path, encoding='utf-8-sig')
            df = pd.concat([existing_df, df], ignore_index=True)
            df.drop_duplicates(subset=['url'], inplace=True) # 중복 URL 제거
        
        df.to_csv(file_path, index=False, encoding='utf-8-sig')
        self.logger.info(f'데이터가 다음 위치에 저장되었습니다: {file_path}. 총 {len(df)}개.')


