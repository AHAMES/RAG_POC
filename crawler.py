import re
import requests
from bs4 import BeautifulSoup

# --- Config ---
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; GameNotesBot/1.0)"}
TIMEOUT = 10


def extract_urls(text: str) -> list[str]:
    """Find all https:// URLs in a block of text."""
    return re.findall(r'https?://[^\s\)\]\>\"]+', text)


def crawl_url(url: str) -> str | None:
    """Fetch a URL and return its cleaned main text content."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"  ⚠ Could not fetch {url}: {e}")
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Prefer main content containers if they exist
    main = (
        soup.find("main") or
        soup.find("article") or
        soup.find(id="mw-content-text") or   # Wikipedia/wiki pattern
        soup.find(class_="mw-parser-output") or
        soup.body
    )

    if not main:
        return None

    text = main.get_text(separator="\n")
    # Collapse excessive whitespace
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return text


def fetch_urls_from_text(text: str) -> str:
    """
    Extract all URLs from a text block, crawl each one,
    and return a single appended string of all crawled content.
    """
    urls = extract_urls(text)
    if not urls:
        return ""

    appended = []
    for url in urls:
        print(f"  🌐 Crawling: {url}")
        content = crawl_url(url)
        if content:
            appended.append(f"[Crawled from: {url}]\n{content}")
            print(f"     ✓ {len(content)} characters extracted")

    return "\n\n".join(appended)