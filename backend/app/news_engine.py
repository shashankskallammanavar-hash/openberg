"""Zero-key multi-source corporate news fetcher & financial event classifier.
Combines Yahoo Finance news, Google News RSS (India edition), and GDELT v2
historical headlines, then scores each item as Good / Neutral / Bad along with
corporate event tags (Merger, Layoff, Earnings, Tax/Regulatory, Expansion, Analyst).
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from . import db

_IST = timezone(timedelta(hours=5, minutes=30))
_NSE_CLOSE_MINUTES = 15 * 60 + 30

_ANALYZER = SentimentIntensityAnalyzer()

# Domain-specific financial adjustments (VADER misses financial nuance like "tax demand" or "order win")
_POSITIVE_PHRASES: dict[str, float] = {
    "order win": 0.45,
    "wins order": 0.45,
    "bags order": 0.45,
    "profit jumps": 0.50,
    "profit surges": 0.55,
    "net profit rises": 0.45,
    "beats estimates": 0.50,
    "beat estimates": 0.50,
    "record revenue": 0.45,
    "buyback": 0.35,
    "special dividend": 0.40,
    "dividend": 0.25,
    "upgrade": 0.40,
    "upgraded": 0.40,
    "outperform": 0.35,
    "expansion": 0.25,
    "strategic partnership": 0.30,
    "regulatory approval": 0.35,
    "usfda approval": 0.45,
    "demerger": 0.20,
    "acquisition": 0.15,
    "debt reduction": 0.35,
    "margin expansion": 0.40,
}

_NEGATIVE_PHRASES: dict[str, float] = {
    "layoff": -0.55,
    "layoffs": -0.55,
    "job cut": -0.55,
    "job cuts": -0.55,
    "retrench": -0.50,
    "downsizing": -0.45,
    "strike": -0.40,
    "tax demand": -0.50,
    "gst demand": -0.50,
    "tax notice": -0.45,
    "penalty": -0.45,
    "fine": -0.35,
    "sebi notice": -0.50,
    "show cause": -0.40,
    "downgrade": -0.45,
    "downgraded": -0.45,
    "misses estimates": -0.50,
    "missed estimates": -0.50,
    "profit drops": -0.50,
    "profit falls": -0.45,
    "profit slumps": -0.55,
    "loss widens": -0.55,
    "net loss": -0.45,
    "margin compression": -0.40,
    "recall": -0.45,
    "fraud": -0.70,
    "probe": -0.40,
    "investigation": -0.40,
    "guidance cut": -0.55,
    "cuts guidance": -0.55,
    "slump": -0.40,
    "plunge": -0.50,
    "crash": -0.55,
    "flood": -0.45,
    "fire": -0.45,
    "plant shutdown": -0.55,
    "shutdown": -0.45,
    "cyclone": -0.45,
    "port strike": -0.45,
    "supply disruption": -0.50,
    "force majeure": -0.50,
    "factory halt": -0.55,
}

_EVENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Disruption", ("flood", "fire", "plant shutdown", "shutdown", "cyclone", "earthquake", "port strike", "supply disruption", "force majeure", "factory halt", "lockout")),
    ("Merger", ("merger", "merge", "acquires", "acquisition", "buyout", "takeover", "demerger", "stake sale", "joint venture", "amalgamation")),
    ("Layoff", ("layoff", "layoffs", "job cut", "job cuts", "retrench", "downsizing", "workforce reduction", "furlough", "headcount cut", "strike")),
    ("Tax/Reg", ("tax demand", "gst", "income tax", "tax notice", "sebi", "rbi", "penalty", "antitrust", "cci", "regulatory", "show cause", "compliance")),
    ("Earnings", ("q1", "q2", "q3", "q4", "fy2", "profit", "ebitda", "pat ", "results", "revenue", "margin", "earnings", "dividend", "buyback")),
    ("Expansion", ("order win", "wins order", "bags order", "contract", "capex", "plant", "expansion", "launch", "partnership", "approval", "usfda")),
    ("Analyst", ("upgrade", "upgraded", "downgrade", "downgraded", "target price", "brokerage", "outperform", "underperform", "buy call", "sell call")),
]


def classify_headline(title: str) -> tuple[str, float, str]:
    """Classify a headline into (sentiment_label, sentiment_score, event_type)."""
    text = (title or "").strip()
    lower = text.lower()

    vader_score = _ANALYZER.polarity_scores(text)["compound"]
    adj = 0.0
    for phrase, weight in _POSITIVE_PHRASES.items():
        if phrase in lower:
            adj += weight
    for phrase, weight in _NEGATIVE_PHRASES.items():
        if phrase in lower:
            adj += weight

    score = max(-1.0, min(1.0, 0.55 * vader_score + 0.75 * math.tanh(adj)))

    if score >= 0.12:
        label = "Good"
    elif score <= -0.12:
        label = "Bad"
    else:
        label = "Neutral"

    event_type = "General"
    for tag, keywords in _EVENT_RULES:
        if any(re.search(rf"\b{re.escape(kw.strip())}", lower) for kw in keywords):
            event_type = tag
            break

    return label, round(float(score), 4), event_type


def _parse_date_iso(raw: Any) -> str:
    """Parse headline timestamp into IST (`YYYY-MM-DD HH:MM IST`) or date-only (`YYYY-MM-DD`)."""
    now_ist = datetime.now(_IST).strftime("%Y-%m-%d %H:%M IST")
    if raw is None:
        return now_ist
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(float(raw), tz=timezone.utc).astimezone(_IST).strftime("%Y-%m-%d %H:%M IST")
    s = str(raw).strip()
    if not s:
        return now_ist
    try:
        # GDELT compact UTC: YYYYMMDDTHHMMSSZ
        if re.fullmatch(r"\d{8}T\d{6}Z?", s):
            dt = datetime.strptime(s[:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc).astimezone(_IST)
            return dt.strftime("%Y-%m-%d %H:%M IST")
        # Full ISO timestamp (with T/space & time)
        if len(s) >= 16 and s[4] == "-" and s[7] == "-" and ("T" in s or " " in s):
            clean = s.replace(" IST", "+05:30").replace("Z", "+00:00")
            dt = datetime.fromisoformat(clean)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_IST)
            else:
                dt = dt.astimezone(_IST)
            return dt.strftime("%Y-%m-%d %H:%M IST")
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            return s
        if len(s) >= 8 and s[:8].isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_IST).strftime("%Y-%m-%d %H:%M IST")
    except Exception:
        return now_ist


def effective_nse_event_date(published_at: str) -> pd.Timestamp:
    """Return the first NSE calendar date that can react to a headline without post-close leakage.

    - Headlines stamped before 15:30 IST stay on their calendar date.
    - Headlines stamped >= 15:30 IST, or date-only records lacking an intraday clock time,
      shift forward +1 calendar day before snapping onto the NSE trading calendar.
    """
    s = (published_at or "").strip()
    clean = re.sub(r"\s+IST$", "", s)
    has_time = bool(re.search(r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}", clean))
    dt = pd.to_datetime(clean)
    if has_time:
        mins = int(dt.hour) * 60 + int(dt.minute)
        if mins >= _NSE_CLOSE_MINUTES:
            return dt.normalize() + pd.Timedelta(days=1)
        return dt.normalize()
    return dt.normalize() + pd.Timedelta(days=1)


def _fetch_yfinance_news(ticker: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    try:
        t = yf.Ticker(ticker)
        raw_news = t.news or []
        for entry in raw_news:
            content = entry.get("content") if isinstance(entry, dict) else None
            if isinstance(content, dict):
                title = content.get("title") or ""
                pub = content.get("pubDate") or content.get("displayTime")
                provider = (content.get("provider") or {}).get("displayName", "Yahoo Finance")
                url = (content.get("canonicalUrl") or {}).get("url") or (content.get("clickThroughUrl") or {}).get("url") or ""
            else:
                title = entry.get("title") or ""
                pub = entry.get("providerPublishTime")
                provider = entry.get("publisher") or "Yahoo Finance"
                url = entry.get("link") or ""
            if not title:
                continue
            label, score, ev_type = classify_headline(title)
            items.append(
                {
                    "ticker": ticker.upper(),
                    "published_at": _parse_date_iso(pub),
                    "title": title.strip(),
                    "url": url,
                    "source": provider,
                    "sentiment_label": label,
                    "sentiment_score": score,
                    "event_type": ev_type,
                }
            )
    except Exception:
        pass
    return items


def _clean_company_core(company_name: str, ticker: str) -> str:
    if not company_name:
        return ticker.split(".")[0]
    cleaned = re.sub(
        r"\b(limited|ltd\.?|corp\.?|corporation|industries|inc\.?|plc)\b",
        "",
        company_name.split("(")[0],
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
    return cleaned or ticker.split(".")[0]


def _is_relevant_headline(title: str, ticker: str, company_name: str) -> bool:
    """Reject noisy sibling-company matches (e.g. Reliance Power for RELIANCE.NS)."""
    lower = title.lower()
    sym = ticker.upper()
    if sym == "RELIANCE.NS":
        if any(bad in lower for bad in ("reliance power", "rpower", "reliance infra", "reliance home", "reliance naval", "anil ambani")):
            return False
    if sym == "TMPV.NS" or sym == "TATAMOTORS.NS":
        if any(bad in lower for bad in ("tata steel", "tata power", "tata elxsi", "tata chemicals", "tata consumer", "tcs ")) and "tata motors" not in lower:
            return False
    if sym == "TATASTEEL.NS" and "tata motors" in lower and "tata steel" not in lower:
        return False
    if sym == "TCS.NS" and "tata motors" in lower and "tcs" not in lower and "consultancy" not in lower:
        return False

    core = _clean_company_core(company_name, ticker).lower()
    base_sym = sym.split(".")[0].lower()
    tokens = [w for w in core.split() if len(w) >= 3]
    if base_sym in lower or core in lower:
        return True
    if len(tokens) >= 2 and all(t in lower for t in tokens[:2]):
        return True
    return len(tokens) == 1 and tokens[0] in lower


def _fetch_google_news_rss(ticker: str, company_name: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    clean_sym = ticker.split(".")[0]
    core = _clean_company_core(company_name, ticker)
    if company_name and len(core.split()) >= 2:
        # Use strict multi-word brand/company phrase to avoid sibling groups like "Reliance Power"
        query_term = f'"{company_name.split("(")[0].strip()}" OR "{core}" (stock OR shares OR NSE OR profit OR merger OR layoff)'
    else:
        query_term = f'"{core}" OR "{clean_sym}" stock NSE'
    url = f"https://news.google.com/rss/search?q={quote_plus(query_term)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                return items
            feed = feedparser.parse(resp.text)
            for entry in feed.entries[:40]:
                title = getattr(entry, "title", "")
                if not title or not _is_relevant_headline(title, ticker, company_name):
                    continue
                link = getattr(entry, "link", "")
                source_obj = getattr(entry, "source", None)
                source_name = source_obj.get("title", "Google News") if isinstance(source_obj, dict) else "Google News"
                pub = getattr(entry, "published", None)
                label, score, ev_type = classify_headline(title)
                items.append(
                    {
                        "ticker": ticker.upper(),
                        "published_at": _parse_date_iso(pub),
                        "title": title.strip(),
                        "url": link,
                        "source": source_name,
                        "sentiment_label": label,
                        "sentiment_score": score,
                        "event_type": ev_type,
                    }
                )
    except Exception:
        pass
    return items


def _fetch_gdelt_news(ticker: str, company_name: str) -> list[dict[str, Any]]:
    """Fetch broader historical corporate headlines via free GDELT v2 Doc API."""
    items: list[dict[str, Any]] = []
    term = company_name.split("(")[0].strip() if company_name else ticker.split(".")[0]
    # Keep query focused on corporate/market events
    q = f'"{term}" (shares OR stock OR profit OR merger OR layoff OR tax OR earnings)'
    url = (
        "https://api.gdeltproject.org/api/v2/doc/doc"
        f"?query={quote_plus(q)}&mode=ArtList&maxrecords=40&timespan=18m&format=json"
    )
    try:
        with httpx.Client(timeout=7.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "OpenBergTerminal/1.0"})
            if resp.status_code != 200:
                return items
            data = resp.json()
            for art in (data.get("articles") or [])[:40]:
                title = (art.get("title") or "").strip()
                if not title:
                    continue
                seendate = art.get("seendate") or ""
                label, score, ev_type = classify_headline(title)
                items.append(
                    {
                        "ticker": ticker.upper(),
                        "published_at": _parse_date_iso(seendate),
                        "title": title,
                        "url": art.get("url") or "",
                        "source": art.get("domain") or "GDELT",
                        "sentiment_label": label,
                        "sentiment_score": score,
                        "event_type": ev_type,
                    }
                )
    except Exception:
        pass
    return items


def refresh_news_for_ticker(ticker: str, company_name: str = "") -> list[dict[str, Any]]:
    t = ticker.upper()
    db.clear_auto_news_events(t)
    collected: list[dict[str, Any]] = []
    collected.extend(_fetch_yfinance_news(t))
    collected.extend(_fetch_google_news_rss(t, company_name))
    collected.extend(_fetch_gdelt_news(t, company_name))

    if collected:
        db.upsert_news_events(collected)
    return db.list_news_events(t, limit=250)


def import_news_csv(ticker: str, raw_csv: str) -> int:
    """Import historical news/corporate events from CSV (published_at,title[,sentiment_label,event_type])."""
    t = ticker.upper()
    reader = csv.DictReader(io.StringIO(raw_csv))
    events: list[dict[str, Any]] = []
    for row in reader:
        title = (row.get("title") or "").strip()
        pub = (row.get("published_at") or row.get("date") or "").strip()
        if not title or not pub:
            continue
        auto_lbl, auto_score, auto_type = classify_headline(title)
        lbl = (row.get("sentiment_label") or "").strip().capitalize()
        if lbl in ("Good", "Neutral", "Bad"):
            score = {"Good": 0.65, "Bad": -0.65, "Neutral": 0.0}[lbl]
            manual = 1
        else:
            lbl = auto_lbl
            score = auto_score
            manual = 0
        ev_type = (row.get("event_type") or "").strip() or auto_type
        events.append(
            {
                "ticker": t,
                "published_at": _parse_date_iso(pub),
                "title": title,
                "url": (row.get("url") or "").strip(),
                "source": (row.get("source") or "User CSV").strip(),
                "sentiment_label": lbl,
                "sentiment_score": score,
                "event_type": ev_type,
                "manual_override": manual,
            }
        )
    if events:
        db.upsert_news_events(events)
    return len(events)


def get_news_for_ticker(
    ticker: str,
    company_name: str = "",
    force_refresh: bool = False,
    snapshot_only: bool = False,
) -> list[dict[str, Any]]:
    existing = db.list_news_events(ticker.upper(), limit=250)
    if snapshot_only:
        return existing
    if existing and not force_refresh:
        return existing
    return refresh_news_for_ticker(ticker, company_name)
