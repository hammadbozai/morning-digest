import os
import smtplib
import feedparser
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")
RECIPIENT_EMAIL = os.getenv("RECIPIENT_EMAIL")

FEEDS = {
    "finance": [
        ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
        ("MarketWatch", "https://feeds.marketwatch.com/marketwatch/topstories/"),
        ("Yahoo Finance", "https://finance.yahoo.com/rss/topstories"),
        ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
        ("Guardian Business", "https://www.theguardian.com/uk/business/rss"),
        ("Axios", "https://api.axios.com/feed/"),
    ],
    "geopolitics": [
        ("NPR World", "https://feeds.npr.org/1004/rss.xml"),
        ("Foreign Policy", "https://foreignpolicy.com/feed/"),
        ("Deutsche Welle", "https://rss.dw.com/rdf/rss-en-world"),
    ],
    "tech": [
        ("Hacker News", "https://hnrss.org/frontpage"),
        ("TechCrunch", "https://techcrunch.com/feed/"),
        ("The Verge", "https://www.theverge.com/rss/index.xml"),
        ("Wired", "https://www.wired.com/feed/rss"),
    ],
    "creator_economy": [
        ("Digiday", "https://digiday.com/feed/"),
        ("Social Media Today", "https://www.socialmediatoday.com/feeds/all.rss"),
    ],
}

MAX_ARTICLES_PER_SOURCE = 4


def fetch_articles(feeds: dict) -> dict:
    articles_by_category = {}
    for category, sources in feeds.items():
        articles = []
        for source_name, url in sources:
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:MAX_ARTICLES_PER_SOURCE]:
                    title = entry.get("title", "").strip()
                    summary = entry.get("summary", entry.get("description", "")).strip()
                    # Strip any HTML tags from summary for cleaner Gemini input
                    import re
                    summary = re.sub(r"<[^>]+>", "", summary)[:300]
                    if title:
                        articles.append(f"[{source_name}] {title}. {summary}")
            except Exception as e:
                print(f"  Warning: could not fetch {source_name} ({url}): {e}")
        articles_by_category[category] = articles
    return articles_by_category


def build_gemini_prompt(articles: dict) -> str:
    sections = {
        "finance": ("Money Talk", articles.get("finance", [])),
        "geopolitics": ("World Lore", articles.get("geopolitics", [])),
        "tech": ("Tech Tea", articles.get("tech", [])),
        "creator_economy": ("Creator Szn", articles.get("creator_economy", [])),
    }

    prompt_parts = [
        "Act as a sharp, witty friend who actually reads the news — someone who cuts through the noise, "
        "adds real perspective, and makes you feel smarter for having read it. "
        "Write a morning digest using ONLY the articles provided below. "
        "Do not hallucinate stories or add information not present in the source material.\n\n"
        "Structure the digest with exactly these five sections:\n"
        "1. **Money Talk** — finance & markets\n"
        "2. **World Lore** — geopolitics & global news\n"
        "3. **Tech Tea** — technology\n"
        "4. **Creator Szn** — creator economy & social media\n"
        "5. **Speed Round** — 5–7 punchy one-liners, one per notable headline across all categories\n\n"
        "For each of the first four sections write 3–5 short paragraphs of analysis, "
        "then end the section with a subsection called **Market Impact** that explains: "
        "(1) how the news in that section could affect the US stock market, "
        "(2) which specific industries or sectors are most exposed, and "
        "(3) specific well-known companies (e.g. Apple, JPMorgan, Tesla) that could be notably helped or hurt. "
        "Be concrete — no vague 'markets may react' filler. "
        "Be direct, insightful, and occasionally funny — but never flippant about serious events. "
        "Here are today's articles:\n\n"
    ]

    for key, (section_name, items) in sections.items():
        prompt_parts.append(f"=== {section_name} ===\n")
        if items:
            prompt_parts.append("\n".join(f"- {a}" for a in items))
        else:
            prompt_parts.append("(No articles available)")
        prompt_parts.append("\n\n")

    return "".join(prompt_parts)


def call_gemini(prompt: str) -> str:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


def parse_digest_sections(raw_text: str) -> dict:
    """Split raw Gemini output into named sections for HTML rendering."""
    import re

    section_map = {
        "Money Talk": "",
        "World Lore": "",
        "Tech Tea": "",
        "Creator Szn": "",
        "Speed Round": "",
    }

    # Match both bold markdown headers and plain headers
    pattern = re.compile(
        r"\*{0,2}(Money Talk|World Lore|Tech Tea|Creator Szn|Speed Round)\*{0,2}",
        re.IGNORECASE,
    )

    parts = pattern.split(raw_text)
    # parts alternates: [preamble, section_name, content, section_name, content, ...]
    i = 1
    while i < len(parts) - 1:
        name = parts[i].strip()
        content = parts[i + 1].strip()
        for key in section_map:
            if key.lower() == name.lower():
                section_map[key] = content
                break
        i += 2

    return section_map


def markdown_to_html(text: str) -> str:
    """Convert basic markdown (bold, bullets) to HTML."""
    import re

    lines = text.split("\n")
    html_lines = []
    in_list = False
    in_market_impact = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            html_lines.append("")
            continue

        # Market Impact subsection header
        if re.match(r"^\*{0,2}Market Impact\*{0,2}:?$", stripped, re.IGNORECASE):
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            html_lines.append('<div class="market-impact"><div class="market-impact-header">📈 Market Impact</div>')
            in_market_impact = True
            continue

        # Bullet points
        if stripped.startswith(("- ", "* ", "• ")):
            if not in_list:
                html_lines.append("<ul>")
                in_list = True
            item = stripped[2:].strip()
            item = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", item)
            html_lines.append(f"<li>{item}</li>")
        else:
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            para = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", stripped)
            html_lines.append(f"<p>{para}</p>")

    if in_list:
        html_lines.append("</ul>")
    if in_market_impact:
        html_lines.append("</div>")

    return "\n".join(html_lines)


def build_html_email(sections: dict, date_str: str) -> str:
    section_config = [
        ("Money Talk", "#00c896", "💰"),
        ("World Lore", "#4a9eff", "🌍"),
        ("Tech Tea", "#b87cff", "💻"),
        ("Creator Szn", "#ff7c4a", "✨"),
        ("Speed Round", "#ffd700", "⚡"),
    ]

    section_blocks = []
    for name, color, icon in section_config:
        content = sections.get(name, "")
        if not content:
            continue
        body_html = markdown_to_html(content)
        section_blocks.append(f"""
        <div class="section">
          <div class="section-header" style="border-left: 4px solid {color};">
            <span class="section-icon">{icon}</span>
            <span class="section-title" style="color: {color};">{name}</span>
          </div>
          <div class="section-body">
            {body_html}
          </div>
        </div>
        """)

    sections_html = "\n".join(section_blocks)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Morning Digest — {date_str}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: #0f1117;
      color: #e1e4e8;
      padding: 24px 16px;
    }}
    .wrapper {{
      max-width: 680px;
      margin: 0 auto;
    }}
    .header {{
      background: linear-gradient(135deg, #1a1d2e 0%, #0f1117 100%);
      border: 1px solid #2a2d3e;
      border-radius: 12px 12px 0 0;
      padding: 36px 32px 28px;
      text-align: center;
    }}
    .header-eyebrow {{
      font-size: 11px;
      letter-spacing: 3px;
      text-transform: uppercase;
      color: #6e7681;
      margin-bottom: 10px;
    }}
    .header-title {{
      font-size: 32px;
      font-weight: 700;
      color: #ffffff;
      letter-spacing: -0.5px;
    }}
    .header-title span {{
      background: linear-gradient(90deg, #00c896, #4a9eff);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }}
    .header-date {{
      font-size: 13px;
      color: #6e7681;
      margin-top: 8px;
    }}
    .content {{
      background: #161b22;
      border: 1px solid #2a2d3e;
      border-top: none;
      border-radius: 0 0 12px 12px;
      padding: 8px 0 24px;
    }}
    .section {{
      padding: 24px 32px;
      border-bottom: 1px solid #1e2330;
    }}
    .section:last-child {{
      border-bottom: none;
    }}
    .section-header {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding-left: 14px;
      margin-bottom: 16px;
    }}
    .section-icon {{
      font-size: 18px;
    }}
    .section-title {{
      font-size: 15px;
      font-weight: 700;
      letter-spacing: 1.5px;
      text-transform: uppercase;
    }}
    .section-body p {{
      font-size: 14.5px;
      line-height: 1.75;
      color: #c9d1d9;
      margin-bottom: 12px;
    }}
    .section-body p:last-child {{ margin-bottom: 0; }}
    .section-body ul {{
      padding-left: 18px;
      margin-bottom: 12px;
    }}
    .section-body li {{
      font-size: 14px;
      line-height: 1.7;
      color: #c9d1d9;
      margin-bottom: 6px;
    }}
    .section-body strong {{ color: #ffffff; }}
    .market-impact {{
      margin-top: 18px;
      background: #1a2235;
      border: 1px solid #2a3a55;
      border-left: 3px solid #4a9eff;
      border-radius: 6px;
      padding: 14px 16px;
    }}
    .market-impact-header {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 1.5px;
      text-transform: uppercase;
      color: #4a9eff;
      margin-bottom: 10px;
    }}
    .market-impact p {{ color: #a8b8cc; margin-bottom: 8px; }}
    .market-impact p:last-child {{ margin-bottom: 0; }}
    .market-impact ul {{ padding-left: 16px; margin-bottom: 8px; }}
    .market-impact li {{ color: #a8b8cc; font-size: 13.5px; margin-bottom: 5px; }}
    .footer {{
      text-align: center;
      padding: 20px;
      font-size: 11px;
      color: #3d444d;
      letter-spacing: 0.5px;
    }}
  </style>
</head>
<body>
  <div class="wrapper">
    <div class="header">
      <div class="header-eyebrow">Your daily briefing</div>
      <div class="header-title">Morning <span>Digest</span></div>
      <div class="header-date">{date_str}</div>
    </div>
    <div class="content">
      {sections_html}
    </div>
    <div class="footer">
      Generated by Morning Digest &bull; {date_str}
    </div>
  </div>
</body>
</html>"""


def send_email(html_body: str, date_str: str):
    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Morning Digest — {date_str}"
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = RECIPIENT_EMAIL

    plain_fallback = "Your Morning Digest is ready. View this email in an HTML-capable client."
    msg.attach(MIMEText(plain_fallback, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_ADDRESS, RECIPIENT_EMAIL, msg.as_string())


def main():
    date_str = datetime.now(timezone.utc).strftime("%A, %B %-d, %Y")
    print(f"Morning Digest — {date_str}\n")

    print("Fetching RSS feeds...")
    articles = fetch_articles(FEEDS)
    total = sum(len(v) for v in articles.values())
    print(f"  {total} articles collected across {len(articles)} categories")

    print("Sending to Gemini...")
    prompt = build_gemini_prompt(articles)
    raw_digest = call_gemini(prompt)

    print("Parsing digest sections...")
    sections = parse_digest_sections(raw_digest)
    filled = [k for k, v in sections.items() if v]
    print(f"  Sections populated: {', '.join(filled)}")

    print("Building HTML email...")
    html = build_html_email(sections, date_str)

    print("Sending via Gmail...")
    send_email(html, date_str)
    print(f"  Sent to {RECIPIENT_EMAIL}")

    print("\nDone.")


if __name__ == "__main__":
    main()
