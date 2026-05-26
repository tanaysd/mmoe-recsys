#!/usr/bin/env python3
"""Download MLWhiz Substack posts as markdown with images."""

import hashlib
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import html2text
import requests

BLOG_DIR = Path(__file__).resolve().parent.parent / "docs" / "blog"
IMG_DIR = BLOG_DIR / "images"

URLS = [
    "https://www.mlwhiz.com/p/the-recommenders-playbook-algorithms",
    "https://www.mlwhiz.com/p/the-algorithmic-journey-of-recommender",
    "https://www.mlwhiz.com/p/the-recommendation-engine-under-the",
    "https://www.mlwhiz.com/p/building-youtube-scale-recommendation",
    "https://www.mlwhiz.com/p/from-candidates-to-clicks-the-engineering",
    "https://www.mlwhiz.com/p/cold-start-problem-recsys-modern-approaches",
    "https://www.mlwhiz.com/p/reranking-recsys-diversity-freshness",
    "https://www.mlwhiz.com/p/rnns-to-transformers-sequential-recommenders",
    "https://www.mlwhiz.com/p/semantic-ids-rqvae-generative-recommender",
    "https://www.mlwhiz.com/hstu-meta-recommendation-architecture",
    "https://www.mlwhiz.com/p/hstu-how-meta-built-a-trillion-parameter",
]


def get_slug(url: str) -> str:
    return urlparse(url).path.strip("/").split("/")[-1]


def download_image(img_url: str, slug: str, session: requests.Session) -> str | None:
    """Download an image and return the local relative path."""
    try:
        resp = session.get(img_url, timeout=30)
        resp.raise_for_status()
        ext = Path(urlparse(img_url).path).suffix or ".png"
        url_hash = hashlib.md5(img_url.encode()).hexdigest()[:8]
        filename = f"{slug}-{url_hash}{ext}"
        img_path = IMG_DIR / filename
        img_path.write_bytes(resp.content)
        return f"images/{filename}"
    except Exception as e:
        print(f"  Warning: failed to download image {img_url}: {e}")
        return None


def fetch_post(url: str, session: requests.Session) -> dict | None:
    """Fetch a post via Substack's API endpoint."""
    slug = get_slug(url)
    api_url = f"https://www.mlwhiz.com/api/v1/posts/{slug}"
    resp = session.get(api_url, timeout=30)
    if resp.status_code != 200:
        print(f"  Error: API returned {resp.status_code} for {slug}")
        return None
    return resp.json()


def html_to_markdown(html: str) -> str:
    converter = html2text.HTML2Text()
    converter.body_width = 0
    converter.protect_links = True
    converter.wrap_links = False
    converter.single_line_break = False
    return converter.handle(html)


def rewrite_images(md: str, slug: str, session: requests.Session) -> str:
    """Download images referenced in markdown and rewrite paths to local."""
    img_pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
    def replace_img(match):
        alt = match.group(1)
        img_url = match.group(2)
        if img_url.startswith(("http://", "https://")):
            local_path = download_image(img_url, slug, session)
            if local_path:
                return f"![{alt}]({local_path})"
        return match.group(0)
    return img_pattern.sub(replace_img, md)


def main():
    cookie = os.environ.get("SUBSTACK_SID")
    if not cookie and len(sys.argv) > 1:
        cookie = sys.argv[1]
    if not cookie:
        print("Usage: set SUBSTACK_SID env var or pass cookie as first arg")
        sys.exit(1)

    BLOG_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.cookies.set("substack.sid", cookie, domain=".substack.com")
    session.cookies.set("substack.sid", cookie, domain="www.mlwhiz.com")
    session.headers["User-Agent"] = "Mozilla/5.0"

    for i, url in enumerate(URLS, 1):
        slug = get_slug(url)
        print(f"[{i}/{len(URLS)}] Fetching {slug}...")

        post = fetch_post(url, session)
        if not post:
            continue

        title = post.get("title", slug)
        subtitle = post.get("subtitle", "")
        date = post.get("post_date", "")[:10]
        body_html = post.get("body_html", "")

        if not body_html:
            print(f"  Warning: no body_html — may need auth. Skipping.")
            continue

        body_md = html_to_markdown(body_html)
        body_md = rewrite_images(body_md, slug, session)

        frontmatter = f"# {title}\n\n"
        if subtitle:
            frontmatter += f"*{subtitle}*\n\n"
        if date:
            frontmatter += f"**Date:** {date}\n\n"
        frontmatter += f"**Source:** {url}\n\n---\n\n"

        out_path = BLOG_DIR / f"{slug}.md"
        out_path.write_text(frontmatter + body_md, encoding="utf-8")
        print(f"  Saved: {out_path.name}")

    print("\nDone!")


if __name__ == "__main__":
    main()
