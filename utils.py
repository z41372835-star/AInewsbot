from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import streamlit as st


# Optional imports guarded to avoid hard failures
try:
    import feedparser  # type: ignore
except Exception:  # pragma: no cover
    feedparser = None

try:
    from nltk.sentiment import SentimentIntensityAnalyzer  # type: ignore
    import nltk  # type: ignore
except Exception:  # pragma: no cover
    SentimentIntensityAnalyzer = None
    nltk = None

try:
    from sklearn.feature_extraction.text import CountVectorizer
except Exception:  # pragma: no cover
    CountVectorizer = None

try:
    from gtts import gTTS  # type: ignore
except Exception:  # pragma: no cover
    gTTS = None

DATA_DIR = Path(".ai_news_data")


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def inject_pastel_theme_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --pastel-bg: #f7f5fb; /* lavender tint */
                --pastel-card: #ffffff;
                --pastel-accent: #a3c4f3; /* soft blue */
                --pastel-accent-2: #f9c6d0; /* pink */
                --pastel-accent-3: #b8e0d2; /* mint */
                --pastel-accent-4: #ffd9a0; /* peach */
                --pastel-text: #2c2c2c; /* dark pastel for contrast */
                --shadow: 0 6px 24px rgba(50, 50, 93, 0.06), 0 2px 6px rgba(0,0,0,0.04);
                --radius: 16px;
            }

            .block-container { padding-top: 1.5rem; }

            body, .stApp { background: var(--pastel-bg) !important; color: var(--pastel-text) !important; }
            header, .st-emotion-cache-18ni7ap, .st-emotion-cache-12fmjuu { background: transparent !important; }

            /* Sidebar */
            section[data-testid="stSidebar"] { background: #f2f7ff !important; }
            section[data-testid="stSidebar"] * { color: var(--pastel-text) !important; }

            .pastel-header { padding: 12px 8px 22px 8px; }
            .pastel-header .title { font-size: 36px; font-weight: 800; letter-spacing: 0.5px; }
            .pastel-header .subtitle { color: #5a5a6e; }

            /* Cards */
            .news-card { background: var(--pastel-card); border-radius: var(--radius); padding: 20px; margin: 10px 0; box-shadow: var(--shadow); animation: fadeIn 0.6s ease; }
            .news-card .headline { font-size: 22px; font-weight: 700; border-bottom: 3px solid var(--pastel-accent); display: inline-block; padding-bottom: 4px; }
            .news-card .summary { color: #4a4a59; margin: 10px 0; }
            .news-card .meta { font-size: 13px; color: #6b6b7a; }

            .warning-card { background: #fff5f6; border-left: 5px solid var(--pastel-accent-2); padding: 18px; border-radius: var(--radius); box-shadow: var(--shadow); }

            .stButton>button { background: var(--pastel-accent-3); color: var(--pastel-text); border: none; border-radius: 12px; padding: 8px 14px; box-shadow: var(--shadow); transition: transform 0.08s ease, box-shadow 0.2s ease; }
            .stButton>button:hover { transform: translateY(-1px); box-shadow: 0 8px 28px rgba(50, 50, 93, 0.12), 0 4px 8px rgba(0,0,0,0.06); }

            .stProgress > div > div > div > div { background-color: var(--pastel-accent) !important; }

            .stTextInput>div>div>input, .stTextArea textarea { background: #f9fbff !important; border-radius: 12px; }

            .streak-chip { display:inline-block; background: #fff; border-radius: 999px; padding: 6px 12px; box-shadow: var(--shadow); font-weight: 600; }

            .fade-in-sep { height: 8px; opacity: 0; animation: fadeIn 0.8s ease forwards; }

            @keyframes fadeIn { from { opacity: 0; transform: translateY(6px);} to { opacity: 1; transform: none;} }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_shimmer_loader_css() -> None:
    st.markdown(
        """
        <style>
        .shimmer {
            position: relative; overflow: hidden; background: #eef2ff; border-radius: 14px; height: 14px;
        }
        .shimmer-block { height: 60px; margin: 6px 0 18px 0; }
        .shimmer::after {
            content: ""; position: absolute; top:0; left:-150px; height: 100%; width: 150px;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.6), transparent);
            animation: shimmer 1.2s infinite;
        }
        @keyframes shimmer { 100% { transform: translateX(300%); } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_flip_card_css() -> None:
    st.markdown(
        """
        <style>
        .card-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 16px; }
        .flip-card { perspective: 1000px; }
        .flip-inner { position: relative; width: 100%; height: 200px; text-align: left; transition: transform 0.6s; transform-style: preserve-3d; }
        input[type=checkbox].flip-toggle { display:none; }
        input[type=checkbox].flip-toggle:checked + label .flip-inner { transform: rotateY(180deg); }
        .flip-front, .flip-back { position: absolute; width: 100%; height: 100%; backface-visibility: hidden; border-radius: var(--radius); box-shadow: var(--shadow); padding: 16px; }
        .flip-front { background: #eaf2ff; display:flex; align-items:center; justify-content:center; font-weight: 800; font-size: 20px; border: 2px solid #cfe0ff; }
        .flip-back { background: #ffffff; transform: rotateY(180deg); border: 2px solid #ececff; }
        .flip-hint { font-size: 12px; color: #6b6b7a; margin-top: 6px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_vader() -> Optional[SentimentIntensityAnalyzer]:
    if SentimentIntensityAnalyzer is None:
        return None
    try:
        # Ensure lexicon is present
        import nltk  # type: ignore
        nltk.download('vader_lexicon', quiet=True)
        return SentimentIntensityAnalyzer()
    except Exception:
        return None


def analyze_sentiment_batch(texts: List[str]) -> List[Dict[str, float | str]]:
    sia = _init_vader()
    results: List[Dict[str, float | str]] = []
    for t in texts:
        if not sia:
            results.append({"compound": 0.0, "label": "neutral"})
            continue
        scores = sia.polarity_scores(t or "")
        label = "positive" if scores["compound"] > 0.2 else ("negative" if scores["compound"] < -0.2 else "neutral")
        scores["label"] = label
        results.append(scores)  # type: ignore[arg-type]
    return results


@st.cache_data(ttl=60)
def fetch_ai_news(query: str = "Artificial Intelligence", source: str = "Google News RSS", max_items: int = 20, days: int = 7) -> List[Dict]:
    articles: List[Dict] = []

    if source.startswith("Google"):
        if not feedparser:
            return []
        rss_url = f"https://news.google.com/rss/search?q={query.replace(' ', '+')}+when:{days}d&hl=en-US&gl=US&ceid=US:en"
        try:
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:max_items]:
                articles.append({
                    "title": entry.get("title"),
                    "summary": entry.get("summary"),
                    "link": entry.get("link"),
                    "published": entry.get("published"),
                    "source": getattr(entry, "source", {}).get("title") if hasattr(entry, "source") else "Google News",
                })
        except Exception:
            return []
    else:
        # NewsAPI route
        api_key = st.secrets.get("NEWSAPI_KEY") if hasattr(st, "secrets") else None
        if not api_key:
            st.warning("NEWSAPI_KEY missing in secrets. Falling back to Google News RSS.")
            return fetch_ai_news(query=query, source="Google News RSS", max_items=max_items)

        import requests  # local import
        url = "https://newsapi.org/v2/everything"
        to_date = datetime.utcnow().date()
        from_date = to_date - timedelta(days=days)
        params = {
            "q": query,
            "language": "en",
            "pageSize": max_items,
            "sortBy": "publishedAt",
            "from": from_date.strftime("%Y-%m-%d"),
            "to": to_date.strftime("%Y-%m-%d"),
        }
        headers = {"X-Api-Key": api_key}
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            data = resp.json()
            for a in data.get("articles", []):
                articles.append({
                    "title": a.get("title"),
                    "summary": a.get("description"),
                    "url": a.get("url"),
                    "publishedAt": a.get("publishedAt"),
                    "source": a.get("source", {}).get("name"),
                })
        except Exception:
            return []

    return articles


def summarize_text(text: str, max_chars: int = 220) -> str:
    if not text:
        return ""
    t = text.strip().replace("\n", " ")
    if len(t) <= max_chars:
        return t
    # try cut on sentence boundary
    stop = max(t.rfind(". ", 0, max_chars), t.rfind("; ", 0, max_chars), t.rfind(", ", 0, max_chars))
    if stop < 40:
        stop = max_chars
    return t[:stop].rstrip() + "…"


def extract_keywords(texts: List[str], top_k: int = 10) -> List[Tuple[str, int]]:
    if not texts:
        return []
    if CountVectorizer is None:
        # naive fallback
        tokens: List[str] = []
        fillers = set(["the","from","says","and","or","a","an","to","in","of","on","for","with"])
        for t in texts:
            for w in (t or "").lower().split():
                w = ''.join(ch for ch in w if ch.isalnum())
                if len(w) < 3 or w in fillers:
                    continue
                tokens.append(w)
        cnt = Counter(tokens)
        return cnt.most_common(top_k)

    vect = CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
    X = vect.fit_transform(texts)
    sums = X.sum(axis=0)
    freq = [(word, int(sums[0, idx])) for word, idx in vect.vocabulary_.items()]
    freq.sort(key=lambda x: x[1], reverse=True)
    return freq[:top_k]


def buzz_meter_value(articles: List[Dict]) -> int:
    # Simple proxy: number of articles normalized to 0-100 scale
    n = len(articles)
    return max(5, min(100, int(100 * (n / 40))))


def tts_generate_mp3(text: str) -> Optional[Path]:
    if not gTTS:
        return None
    try:
        ensure_data_dir()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        out = DATA_DIR / f"tts_{ts}.mp3"
        gTTS(text=text, lang='en').save(str(out))
        return out
    except Exception:
        return None


# Streak persistence
STREAK_FILE = DATA_DIR / "streak.json"


def _load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return {}


def _save_json(path: Path, data: Dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def get_daily_streak() -> int:
    ensure_data_dir()
    data = _load_json(STREAK_FILE)
    return int(data.get("streak", 0))


def increment_daily_streak() -> None:
    ensure_data_dir()
    data = _load_json(STREAK_FILE)
    last = data.get("last_date")
    today = datetime.now().strftime("%Y-%m-%d")
    if last == today:
        # already counted
        return
    streak = int(data.get("streak", 0))
    # naive: if visited yesterday, continue, else reset
    try:
        from datetime import timedelta
        yday = (datetime.strptime(today, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        if last == yday:
            streak += 1
        else:
            streak = 1
    except Exception:
        streak = 1
    data.update({"streak": streak, "last_date": today})
    _save_json(STREAK_FILE, data)


# Simple location heuristics for News Map
KNOWN_PLACES = {
    "San Francisco": (37.7749, -122.4194),
    "New York": (40.7128, -74.0060),
    "London": (51.5074, -0.1278),
    "Paris": (48.8566, 2.3522),
    "Berlin": (52.5200, 13.4050),
    "Tokyo": (35.6895, 139.6917),
    "Beijing": (39.9042, 116.4074),
    "Seoul": (37.5665, 126.9780),
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Sydney": ( -33.8688, 151.2093),
    "Toronto": (43.6532, -79.3832),
}


def guess_location_from_text(text: str) -> Optional[Tuple[float, float, str]]:
    if not text:
        return None
    for name, (lat, lon) in KNOWN_PLACES.items():
        if name.lower() in text.lower():
            return lat, lon, name
    return None


# New: fetch_news(query, days) helper for Google News RSS
@st.cache_data(ttl=60)
def fetch_news(query: str = "AI", days: int = 7, max_items: int = 40) -> List[Dict]:
    if not feedparser:
        return []
    q = query.replace(" ", "+")
    rss_url = f"https://news.google.com/rss/search?q={q}+when:{days}d&hl=en-US&gl=US&ceid=US:en"
    articles: List[Dict] = []
    try:
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:max_items]:
            articles.append({
                "title": entry.get("title"),
                "summary": entry.get("summary"),
                "link": entry.get("link"),
                "published": entry.get("published"),
                "source": getattr(entry, "source", {}).get("title") if hasattr(entry, "source") else "Google News",
            })
    except Exception:
        return []
    return articles


# Geocoding with geopy Nominatim
def geocode_locations_for_articles(articles: List[Dict], sentiments: List[Dict]) -> List[Tuple[float, float, str, str, str]]:
    try:
        from geopy.geocoders import Nominatim  # type: ignore
    except Exception:
        # fallback to heuristic known places only
        points: List[Tuple[float, float, str, str, str]] = []
        for a, s in zip(articles, sentiments):
            text = (a.get("title") or "") + " " + (a.get("summary") or "")
            gl = guess_location_from_text(text)
            if not gl:
                continue
            lat, lon, name = gl
            emo = "😊" if s.get("label") == "positive" else ("😐" if s.get("label") == "neutral" else "☹️")
            points.append((lat, lon, name, a.get("title") or "Untitled", emo))
        return points

    geolocator = Nominatim(user_agent="ai_news_app")
    points: List[Tuple[float, float, str, str, str]] = []
    for a, s in zip(articles, sentiments):
        title = a.get("title") or ""
        summary = a.get("summary") or ""
        candidates = []
        for token in (title + " " + summary).split():
            clean = ''.join(ch for ch in token if ch.isalnum() or ch in [',','-'])
            if clean and clean[0].isupper() and len(clean) >= 3:
                candidates.append(clean)
        text_query = " ".join(candidates[:8]) or title
        try:
            loc = geolocator.geocode(text_query, timeout=5)
        except Exception:
            loc = None
        if not loc:
            # try heuristic fallback
            gl = guess_location_from_text(title + " " + summary)
            if not gl:
                continue
            lat, lon, name = gl
        else:
            lat, lon = loc.latitude, loc.longitude
            name = loc.address.split(',')[0] if loc and loc.address else text_query
        emo = "😊" if s.get("label") == "positive" else ("😐" if s.get("label") == "neutral" else "☹️")
        points.append((lat, lon, name, title or "Untitled", emo))
    return points


# Buzzword dataset
BUZZWORDS: Dict[str, List[Dict[str, str]]] = {
    "Easy": [
        {"term": "AI", "definition": "Artificial Intelligence: systems designed to perform tasks that typically require human intelligence.", "fun_fact": "The term 'Artificial Intelligence' was coined in 1956 at the Dartmouth Conference."},
        {"term": "Chatbot", "definition": "A computer program that simulates conversation with users.", "fun_fact": "ELIZA, one of the first chatbots, was built in 1966."},
        {"term": "Machine Learning", "definition": "A type of AI where systems learn patterns from data instead of being explicitly programmed.", "fun_fact": "Netflix uses ML to recommend shows based on your watch history."}
    ],
    "Medium": [
        {"term": "Neural Network", "definition": "A system of algorithms designed to recognize patterns by mimicking how the human brain works.", "fun_fact": "Deep neural networks power image recognition in self-driving cars."},
        {"term": "Prompt Engineering", "definition": "The practice of crafting effective inputs (prompts) to guide AI models’ outputs.", "fun_fact": "Good prompt engineering can drastically improve AI performance without changing the model."},
        {"term": "Generative AI", "definition": "AI that can create new content, like text, images, or music, based on learned patterns.", "fun_fact": "DALL·E, from OpenAI, can generate original art from text prompts."}
    ],
    "Expert": [
        {"term": "LLM", "definition": "Large Language Model: a type of AI trained on massive text datasets to generate human-like text.", "fun_fact": "GPT-4 reportedly has hundreds of billions of parameters."},
        {"term": "Reinforcement Learning", "definition": "An AI training method where agents learn by trial and error, receiving rewards or penalties.", "fun_fact": "DeepMind’s AlphaGo used reinforcement learning to defeat human Go champions."},
        {"term": "Transformers", "definition": "A deep learning architecture that powers most modern LLMs by using attention mechanisms.", "fun_fact": "The 2017 paper *Attention is All You Need* introduced Transformers, revolutionizing AI."}
    ]
}


