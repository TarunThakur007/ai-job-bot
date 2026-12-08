import hashlib
import html
import json
import os
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from jobspy import scrape_jobs

# --- Configuration ---
SEEN_FILE = Path("seen_jobs.json")
GEMINI_MODEL = "gemini-2.5-flash"

PRIVATE_SEARCH_TERMS = [
    "AI Engineer",
    "Machine Learning Engineer",
    "Data Scientist",
    "LLM Model Training",
]

GOV_PORTALS = [
    {"name": "Digital India Corporation (DIC)", "url": "https://dic.gov.in/jobs/"},
    {"name": "C-DAC", "url": "https://www.cdac.in/index.aspx?id=current_jobs"},
    {"name": "NIC Recruitment", "url": "https://www.nic.in/recruitment/"},
    {"name": "DRDO Careers", "url": "https://www.drdo.gov.in/drdo/careers"},
    {"name": "ISRO Careers", "url": "https://www.isro.gov.in/Careers.html"},
]

GOV_KEYWORDS = [
    "ai", "artificial intelligence", "machine learning", "ml",
    "data scientist", "data science", "deep learning", "nlp",
    "llm", "computer vision", "model training", "scientist",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


# --- Deduplication Helpers ---
def load_seen_jobs() -> set:
    if SEEN_FILE.exists():
        try:
            return set(json.loads(SEEN_FILE.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            return set()
    return set()


def save_seen_jobs(seen: set) -> None:
    # Keep the most recent 5,000 hashes so the file stays lightweight
    trimmed = list(seen)[-5000:]
    SEEN_FILE.write_text(json.dumps(trimmed, indent=2), encoding="utf-8")


def job_hash(url: str, title: str) -> str:
    raw = f"{url.strip().lower()}|{title.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# --- Scrapers ---
def fetch_private_jobs() -> list[dict]:
    collected = []
    for term in PRIVATE_SEARCH_TERMS:
        try:
            df = scrape_jobs(
                site_name=["indeed", "linkedin", "glassdoor"],
                search_term=term,
                location="India",
                results_wanted=10,
                hours_old=24,
                country_indeed="India",
            )
            for _, row in df.iterrows():
                url = str(row.get("job_url") or "").strip()
                title = str(row.get("title") or "").strip()
                if not url or not title:
                    continue
                collected.append({
                    "title": title,
                    "company": str(row.get("company") or "Unknown").strip(),
                    "location": str(row.get("location") or "India").strip(),
                    "sector": "Private",
                    "url": url,
                    "snippet": str(row.get("description") or "")[:400],
                })
            time.sleep(2)  # Avoid rate limiting
        except Exception as exc:
            print(f"[Private Scraper Warning] '{term}' failed: {exc}")
    return collected


def fetch_gov_jobs() -> list[dict]:
    collected = []
    for portal in GOV_PORTALS:
        try:
            resp = requests.get(portal["url"], headers=HEADERS, timeout=20)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                text = " ".join(a.get_text(strip=True).split())
                if len(text) < 6:
                    continue
                if any(kw in text.lower() for kw in GOV_KEYWORDS):
                    full_url = urljoin(portal["url"], a["href"])
                    collected.append({
                        "title": text[:160],
                        "company": portal["name"],
                        "location": "India (Govt)",
                        "sector": "Government",
                        "url": full_url,
                        "snippet": f"Official notice on {portal['name']}: {text}",
                    })
        except Exception as exc:
            print(f"[Gov Scraper Warning] {portal['name']} failed: {exc}")
    return collected


# --- Gemini Filtering ---
def filter_jobs_with_gemini(jobs: list[dict], api_key: str) -> list[dict]:
    if not jobs:
        return []

    client = genai.Client(api_key=api_key)

    # Cap batch size to keep prompt fast and within token limits
    batch = jobs[:60]
    prompt = f"""
You are a strict technical recruiter filtering job listings for a candidate targeting:
AI Engineering, Machine Learning, LLM/Model Training, Deep Learning, NLP, Computer Vision, and Data Science.

Review the JSON list of jobs below:
- KEEP only genuine technical roles in the target domains (both Private and Government).
- REJECT non-technical sales/marketing roles mentioning AI, pure Excel/BI reporting roles, or irrelevant links (like navigation links).
- Score each kept job from 1 to 10 based on relevance. Keep only jobs with match_score >= 7.

Return ONLY a JSON array of objects with these exact keys:
"title", "company", "location", "sector", "match_score", "url", "reason"

Jobs to evaluate:
{json.dumps(batch, ensure_ascii=False)}
"""

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        filtered = json.loads(response.text)
        if isinstance(filtered, list):
            return sorted(filtered, key=lambda x: x.get("match_score", 0), reverse=True)
    except Exception as exc:
        print(f"[Gemini Filter Error] {exc}")
    return []


# --- Telegram Delivery ---
def send_telegram_messages(jobs: list[dict], token: str, chat_id: str) -> None:
    endpoint = f"https://api.telegram.org/bot{token}/sendMessage"

    if not jobs:
        requests.post(
            endpoint,
            json={
                "chat_id": chat_id,
                "text": "No new high-match AI/ML/Data Science jobs found in the last 24 hours.",
            },
            timeout=15,
        )
        return

    gov_jobs = [j for j in jobs if j.get("sector") == "Government"]
    priv_jobs = [j for j in jobs if j.get("sector") != "Government"]

    lines = [f"<b>Daily AI / ML / Data Science Job Digest ({len(jobs)} new)</b>\n"]

    def format_section(header: str, items: list[dict]) -> None:
        if not items:
            return
        lines.append(f"\n<b>--- {header} ---</b>")
        for idx, j in enumerate(items, 1):
            title = html.escape(str(j.get("title", "Untitled")))
            company = html.escape(str(j.get("company", "Unknown")))
            loc = html.escape(str(j.get("location", "India")))
            score = j.get("match_score", "-")
            reason = html.escape(str(j.get("reason", "")))
            url = html.escape(str(j.get("url", "")))
            lines.append(
                f"{idx}. <b>{title}</b> ({score}/10)\n"
                f"   {company} | {loc}\n"
                f"   <i>{reason}</i>\n"
                f"   <a href=\"{url}\">Apply / View Notice</a>\n"
            )

    format_section("Government Sector", gov_jobs)
    format_section("Private Sector", priv_jobs)

    # Split into chunks under Telegram's 4096-character limit
    message = "\n".join(lines)
    chunks = [message[i : i + 3800] for i in range(0, len(message), 3800)]

    for chunk in chunks:
        resp = requests.post(
            endpoint,
            json={
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        if not resp.ok:
            print(f"[Telegram Error] {resp.status_code}: {resp.text}")


# --- Main Pipeline ---
def main() -> None:
    gemini_key = os.environ.get("GEMINI_API_KEY")
    tg_token = os.environ.get("TELEGRAM_TOKEN")
    tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID")

        missing = [
        name for name, val in [
            ("GEMINI_API_KEY", gemini_key),
            ("TELEGRAM_TOKEN", tg_token),
            ("TELEGRAM_CHAT_ID", tg_chat_id),
        ] if not val
    ]
    if missing:
        raise EnvironmentError(f"Missing these exact variables: {', '.join(missing)}")


    seen = load_seen_jobs()

    raw_jobs = fetch_private_jobs() + fetch_gov_jobs()
    print(f"Fetched {len(raw_jobs)} total raw listings.")

    # Deduplicate against seen_jobs.json and within current run
    new_jobs = []
    for job in raw_jobs:
        h = job_hash(job["url"], job["title"])
        if h not in seen:
            seen.add(h)
            new_jobs.append(job)

    print(f"{len(new_jobs)} new unseen listings after deduplication.")

    filtered_jobs = filter_jobs_with_gemini(new_jobs, gemini_key)
    print(f"{len(filtered_jobs)} listings passed Gemini relevance filter.")

    send_telegram_messages(filtered_jobs, tg_token, tg_chat_id)
    save_seen_jobs(seen)
    print("Done.")


if __name__ == "__main__":
    main()
  
