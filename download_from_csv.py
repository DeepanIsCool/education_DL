import os
import re
import time
import argparse
import requests
import pandas as pd
from tqdm import tqdm

def download_pdfs(csv_path, out_dir="papers_pdf", min_relevance=0):
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Filter by relevance if requested
    if min_relevance > 0:
        df = df[df['relevance_score'] >= min_relevance]
        print(f"Filtered to {len(df)} papers with relevance_score >= {min_relevance}")
        
    s2_api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    api_headers = headers.copy()
    if s2_api_key:
        api_headers["x-api-key"] = s2_api_key

    download_count = 0
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Papers"):
        title = str(row.get("title", ""))
        if title == "nan" or not title:
            continue
            
        source = str(row.get("source", ""))
        paper_id = str(row.get("paper_id", ""))
        arxiv_id = str(row.get("arxiv_id", ""))
        year = str(row.get("year", "0000")).replace(".0", "")
        
        safe_title = re.sub(r'[^\w\-\. ]', '_', title)[:50]
        filename = f"{year}_{safe_title}_{paper_id}.pdf"
        filepath = os.path.join(out_dir, filename)
        
        # Skip if we already downloaded it
        if os.path.exists(filepath):
            continue
            
        pdf_url = None
        
        # 1. Try ArXiv first (faster, no API lookup needed if we have the ID)
        if arxiv_id and arxiv_id != "nan":
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        # 2. Lookup S2 for openAccessPdf
        elif source == "SemanticScholar" and paper_id and paper_id != "nan":
            try:
                r = requests.get(
                    f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}?fields=openAccessPdf", 
                    headers=api_headers, 
                    timeout=10
                )
                if r.status_code == 200:
                    data = r.json()
                    oa = data.get("openAccessPdf")
                    if oa and oa.get("url"):
                        pdf_url = oa.get("url")
                elif r.status_code == 429:
                    time.sleep(3) # Rate limit hit, back off
                    continue
                time.sleep(1.2) # Polite delay for S2 API
            except Exception as e:
                pass
                
        # 3. Download the PDF
        if pdf_url:
            try:
                r = requests.get(pdf_url, headers=headers, stream=True, timeout=15)
                if r.status_code == 200 and 'application/pdf' in r.headers.get('Content-Type', ''):
                    with open(filepath, 'wb') as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                    download_count += 1
                time.sleep(1.0) # Polite delay for PDF download server
            except Exception as e:
                pass
                
    print(f"\nSuccessfully downloaded {download_count} new PDFs to {out_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download PDFs from PRISMA CSV")
    parser.add_argument("csv_file", help="Path to the generated CSV file")
    parser.add_argument("--out-dir", default="papers_pdf", help="Output directory for PDFs")
    parser.add_argument("--min-relevance", type=int, default=0, help="Only download papers with relevance >= this value (e.g. 16)")
    args = parser.parse_args()
    
    download_pdfs(args.csv_file, args.out_dir, args.min_relevance)
