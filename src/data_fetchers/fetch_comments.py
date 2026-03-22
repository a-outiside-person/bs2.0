import requests
import pandas as pd
import time
import random
import os
import re
import json
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def fetch_guba_comments(stock_code, start_page, end_page, output_dir):
    stock_code = str(stock_code).zfill(6)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{stock_code}.csv")
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    }
    
    for page in range(start_page, end_page + 1):
        if page == 1:
            url = f'https://guba.eastmoney.com/list,{stock_code}.html'
        else:
            url = f'https://guba.eastmoney.com/list,{stock_code}_{page}.html'
            
        logger.info(f"正在抓取第 {page} 页: {url}")
        
        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.encoding = 'utf-8'
            
            # Extract JSON data from script tag
            match = re.search(r'var article_list=({.*?});', response.text)
            if not match:
                logger.warning(f"第 {page} 页未找到数据，可能已被封禁或页面结构更改。")
                break
                
            data = json.loads(match.group(1))
            posts = data.get('re', [])
            
            if not posts:
                logger.info("本页无帖子，结束抓取。")
                break
                
            page_data = []
            for post in posts:
                post_id = post.get('post_id', '')
                link = f"https://guba.eastmoney.com/news,{stock_code},{post_id}.html"
                
                page_data.append({
                    '股票代码': stock_code,
                    '标题': post.get('post_title', ''),
                    '作者': post.get('user_nickname', ''),
                    '发帖时间': post.get('post_publish_time', post.get('post_display_time', '')),
                    '阅读量': post.get('post_click_count', 0),
                    '评论数': post.get('post_comment_count', 0),
                    '链接': link
                })
                
            # 每页保存并去重
            if page_data:
                df = pd.DataFrame(page_data)
                
                if os.path.exists(output_file):
                    existing_df = pd.read_csv(output_file, encoding='utf-8-sig')
                    # 合并新数据并去重，基于链接判断
                    combined_df = pd.concat([existing_df, df], ignore_index=True)
                    combined_df.drop_duplicates(subset=['链接'], keep='first', inplace=True)
                    combined_df.to_csv(output_file, index=False, encoding='utf-8-sig')
                    logger.info(f"第 {page} 页完成，已追加写入至 {output_file}，当前总共 {len(combined_df)} 条数据")
                else:
                    df.drop_duplicates(subset=['链接'], keep='first', inplace=True)
                    df.to_csv(output_file, index=False, encoding='utf-8-sig')
                    logger.info(f"第 {page} 页完成，已创建 {output_file}，当前总共 {len(df)} 条数据")
            
        except Exception as e:
            logger.error(f"第 {page} 页抓取失败: {e}")
            break
            
        time.sleep(random.uniform(1.0, 2.0))
        
    logger.info("抓取任务结束。")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="抓取股吧评论")
    parser.add_argument('--stock_code', type=str, default='000001', help='股票代码，例如: 000001')
    parser.add_argument('--start_page', type=int, default=800, help='从第几页开始抓取，例如: 1')
    parser.add_argument('--end_page', type=int, default=1000, help='到第几页结束，例如: 10')
    parser.add_argument('--output_dir', type=str, default=r'c:\Users\21444\Desktop\code\bs2.0\data\guba_comments', help='保存的目录路径')
    
    args = parser.parse_args()
    
    fetch_guba_comments(args.stock_code, args.start_page, args.end_page, args.output_dir)
