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
    # Tech / Research / AI-heavy Govt Agencies
    {"name": "Digital India Corporation (DIC)", "url": "https://dic.gov.in/jobs/"},
    {"name": "C-DAC", "url": "https://www.cdac.in/index.aspx?id=current_jobs"},
    {"name": "NIC Recruitment", "url": "https://www.nic.in/recruitment/"},
    {"name": "DRDO Careers", "url": "https://www.drdo.gov.in/drdo/careers"},
    {"name": "ISRO Careers", "url": "https://www.isro.gov.in/Careers.html"},
    {"name": "BARC Recruitment", "url": "https://recruit.barc.gov.in/"},
    # B.Tech, PSU & Any-Graduate Govt Exams
    {"name": "SSC (Staff Selection Commission)", "url": "https://ssc.gov.in/"},
    {"name": "UPSC", "url": "https://upsc.gov.in/whats-new"},
    {"name": "IBPS (Banking)", "url": "https://www.ibps.in/"},
    {"name": "RRB (Railways)", "url": "https://www.rrbcdg.gov.in/"},
    {"name": "BEL (PSU)", "url": "https://bel-india.in/careers/"},
]

GOV_KEYWORDS = [
    # AI / ML / Data Science
    "ai", "artificial intelligence", "machine learning", "ml",
    "data scientist", "data science", "deep learning", "nlp",
    "llm", "computer vision", "model training",
    # B.Tech / Technical / PSU / Any Graduate
    "b.tech", "btech", "engineer", "scientist", "graduate",
    "recruitment", "vacancy", "notification", "advt", "advertisement",
    "cgl", "je", "junior engineer", "management trainee", "trainee",
    "officer", "po", "clerk", "assistant", "technician", "gate",
    "executive", "apprentice", "project", "fellow", "cs", "it",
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
                    # Capture fuller description for Gemini to summarize
                    "snippet": str(row.get("description") or "")[:1500],
                })
            time.sleep(2)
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
                if len(text) < 8:
                    continue
                lower_text = text.lower()
                if any(kw in lower_text for kw in GOV_KEYWORDS):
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


# --- Gemini Filtering & Description Extraction ---
def filter_jobs_with_gemini(jobs: list[dict], api_key: str) -> list[dict]:
    if not jobs:
        return []

    client = genai.Client(api_key=api_key)
    batch = jobs[:50]

    prompt = f"""
You are a strict career assistant filtering job listings for a B.Tech (CS/IT) graduate in India.

Evaluate the JSON list of listings below and KEEP only items that fit one of these 3 categories:
1. "AI/ML & Data Science (Private)" -> Genuine private-sector AI, Machine Learning, LLM/Model Training, NLP, Computer Vision, or Data Science roles.
2. "AI/ML & Data Science (Govt)" -> Government/PSU/Research roles in AI, ML, Data Science, or Scientific Computing.
3. "Govt Jobs (B.Tech / Any Graduate)" -> Active Indian government or PSU recruitment notifications open to B.Tech/Engineering graduates or Any Graduate (e.g., SSC CGL, RRB, UPSC, IBPS PO/Clerk, PSU Engineer/Trainee, Scientist, Technical Officer).

STRICT REJECTION RULES:
- REJECT admit cards, exam results, answer keys, cutoffs, tender notices, syllabus PDFs, or generic website navigation links (like "Home", "Careers", "Apply Online").
- REJECT non-technical private sales/marketing roles mentioning AI or pure Excel/BI roles.
- Score each kept item from 1 to 10 based on relevance and clarity. Keep only items with match_score >= 7.

For each kept listing, extract a clear, concise summary from the provided snippet:
- "role_summary": 1-2 sentences describing the core responsibilities / what the role does.
- "skills_and_eligibility": Key required skills, tech stack, experience level, or degree eligibility (e.g., "B.Tech CS/IT, Python, PyTorch" or "Any Graduate; check official notice for age/exam details").
- "deadline": Application deadline if mentioned in the text, otherwise "Check link".

Return ONLY a JSON array of objects with these exact keys:
"title", "company", "location", "category", "match_score", "url", "role_summary", "skills_and_eligibility", "deadline"

Listings to evaluate:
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
                "text": "No new high-match AI/ML or Govt (B.Tech / Graduate) job openings found in the last 24 hours.",
            },
            timeout=15,
        )
        return

    categories = [
        "AI/ML & Data Science (Govt)",
        "Govt Jobs (B.Tech / Any Graduate)",
        "AI/ML & Data Science (Private)",
    ]

    blocks = [f"<b>Daily Job Digest ({len(jobs)} new)</b>"]

    for cat in categories:
        items = [j for j in jobs if j.get("category") == cat]
        if not items:
            continue
        blocks.append(f"\n<b>--- {html.escape(cat)} ---</b>")
        for idx, j in enumerate(items, 1):
            title = html.escape(str(j.get("title", "Untitled")))
            company = html.escape(str(j.get("company", "Unknown")))
            loc = html.escape(str(j.get("location", "India")))
            score = j.get("match_score", "-")
            role_summary = html.escape(str(j.get("role_summary", "See official link for full details.")))
            skills = html.escape(str(j.get("skills_and_eligibility", "Check official notice.")))
            deadline = html.escape(str(j.get("deadline", "Check link")))
            url = html.escape(str(j.get("url", "")))

            blocks.append(
                f"{idx}. <b>{title}</b> ({score}/10)\n"
                f"<b>Org:</b> {company} | <b>Loc:</b> {loc}\n"
                f"<b>Role:</b> {role_summary}\n"
                f"<b>Skills / Eligibility:</b> {skills}\n"
                f"<b>Deadline:</b> {deadline}\n"
                f"<a href=\"{url}\">Apply / View Official Notice</a>"
            )

    # Split safely by complete job blocks (never mid-HTML tag)
    chunks = []
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) > 3800:
            if current:
                chunks.append(current)
            current = block
        else:
            current = candidate
    if current:
        chunks.append(current)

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

    missing = []
    if not gemini_key:
        missing.append("GEMINI_API_KEY")
    if not tg_token:
        missing.append("TELEGRAM_TOKEN")
    if not tg_chat_id:
        missing.append("TELEGRAM_CHAT_ID")
    if missing:
        raise EnvironmentError(f"Missing these exact variables: {', '.join(missing)}")

    seen = load_seen_jobs()

    raw_jobs = fetch_private_jobs() + fetch_gov_jobs()
    print(f"Fetched {len(raw_jobs)} total raw listings.")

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
    
