import re
import requests
from bs4 import Tag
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
        soup.find(id="content") or
        soup.find(class_="mw-parser-output") or
        soup.body
    )

    if not main:
        return None
    # Stop at references and similar bottom sections

    # --- Strip noisy classes and ids from main before extraction ---
    noise_ids = {
        "references", "see_also", "notes", "external_links",
        "bibliography", "further_reading", "toc", "catlinks",
        "jump-to-nav", "mw-navigation",
    }
    noise_classes = {
        "reflist", "references", "navbox", "sistersitebox",
        "mw-editsection", "toc", "catlinks", "printfooter",
        "mw-jump-link", "noprint",
        "fw-alignment-on", "fw-alignment-off", "fw-alignment-grid",
        "fw-alignment-cells", "badges-spoilerbanner"
    }

    for tag in main.find_all(True):
        if not isinstance(tag, Tag) or not hasattr(tag, 'get') or tag is None or len(tag.contents) == 0:
            continue
        tag_id = tag.get("id", "").lower().replace(" ", "_")
        tag_classes = {c.lower() for c in tag.get("class", [])}
        if tag_id in noise_ids or tag_classes & noise_classes:
            tag.decompose()


    main_text = main.get_text(separator="\n")
    output_text = ""
    for line in main_text.splitlines():
        if line.strip().lower() in noise_ids:
            break
        output_text = output_text + f"\n{line}"
    # Collapse excessive whitespace
    text = "\n".join(line.strip() for line in output_text.splitlines() if line.strip())
    return text or None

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
        if "(" in url:
            url = url + ")"
        content = crawl_url(url)
        if content:
            appended.append(f"[Crawled from: {url}]\n{content}")
            print(f"     ✓ {len(content)} characters extracted")

    return "\n\n".join(appended)