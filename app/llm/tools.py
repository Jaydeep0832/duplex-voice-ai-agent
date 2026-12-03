"""Real-time data tools for the voice agent (date/time, weather, web search).

Stdlib only, zero additional API keys required. All tool executors are
synchronous and safe to run via ``asyncio.to_thread`` with short timeouts
so voice turns stay responsive.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

_USER_AGENT = "VoiceAgent/1.0 (+https://localhost)"

_WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

REALTIME_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date, day of the week, and local time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone_name": {
                        "type": "string",
                        "description": "Optional IANA timezone such as 'Asia/Kolkata' or 'America/New_York'. Leave empty for local server time.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get live current weather, temperature, humidity, and wind for a city or location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or place name, e.g. 'Gandhinagar', 'London', 'New York'.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search live web knowledge, recent news, prices, sports scores, or current facts not in static training data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise search query.",
                    }
                },
            },
        },
    },
]


def _fetch_json(url: str, timeout: float = 3.5) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _fetch_text(url: str, timeout: float = 3.5) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def get_current_datetime(timezone_name: str = "") -> dict:
    """Return current date, day, and time."""
    tz_label = "local"
    now = datetime.now().astimezone()
    if timezone_name:
        try:
            tz = ZoneInfo(timezone_name.strip())
            now = datetime.now(tz)
            tz_label = timezone_name.strip()
        except Exception:
            pass
    return {
        "date": now.strftime("%Y-%m-%d"),
        "day": now.strftime("%A"),
        "time": now.strftime("%I:%M %p").lstrip("0"),
        "timezone": str(now.tzinfo or tz_label),
    }


def get_current_weather(location: str) -> dict:
    """Look up live weather via Open-Meteo geocoding + forecast API."""
    place = (location or "").strip()
    if not place:
        return {"error": "No location provided."}

    # Try exact query first, then space-collapsed variant (e.g. "Gandhi Nagar" -> "Gandhinagar")
    candidates = [place]
    compact = re.sub(r"\s+", "", place)
    if compact.lower() != place.lower():
        candidates.append(compact)

    hit = None
    for candidate in candidates:
        geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
            {"name": candidate, "count": 5, "language": "en", "format": "json"}
        )
        geo = _fetch_json(geo_url, timeout=3.0)
        results = geo.get("results") or []
        if results:
            best = max(results, key=lambda r: r.get("population") or 0)
            if hit is None or (best.get("population") or 0) > (hit.get("population") or 0):
                hit = best
            if len(candidates) == 1:
                break

    if not hit:
        return {"error": f"Could not find location '{place}'."}

    lat = hit["latitude"]
    lon = hit["longitude"]
    wx_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "timezone": "auto",
            }
        )
    )
    wx = _fetch_json(wx_url, timeout=3.0)
    cur = wx.get("current") or {}
    code = cur.get("weather_code")
    return {
        "location": ", ".join(p for p in [hit.get("name"), hit.get("admin1"), hit.get("country")] if p),
        "temperature_celsius": cur.get("temperature_2m"),
        "feels_like_celsius": cur.get("apparent_temperature"),
        "humidity_percent": cur.get("relative_humidity_2m"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "condition": _WMO_CODES.get(code, "Unknown"),
        "observed_at": cur.get("time"),
    }


def web_search(query: str) -> dict:
    """Fetch concise real-time snippets from DuckDuckGo / Wikipedia."""
    q = (query or "").strip()
    if not q:
        return {"error": "Empty query."}

    snippets: list[str] = []

    # 1. DuckDuckGo Instant Answer API
    try:
        ddg_url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": q, "format": "json", "no_html": 1, "skip_disambig": 1}
        )
        ddg = _fetch_json(ddg_url, timeout=3.0)
        if ddg.get("AbstractText"):
            snippets.append(ddg["AbstractText"])
        elif ddg.get("Answer"):
            snippets.append(str(ddg["Answer"]))
        for topic in (ddg.get("RelatedTopics") or [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                snippets.append(topic["Text"])
    except Exception:
        pass

    # 2. DuckDuckGo Lite HTML snippets if Instant Answer was sparse
    if len(snippets) < 2:
        try:
            lite_url = "https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": q})
            raw_html = _fetch_text(lite_url, timeout=3.5)
            matches = re.findall(
                r'class=["\']result-snippet["\'][^>]*>(.*?)</td>',
                raw_html,
                flags=re.IGNORECASE | re.DOTALL,
            )
            for m in matches[:3]:
                clean = re.sub(r"<[^>]+>", " ", m)
                clean = re.sub(r"\s+", " ", html.unescape(clean)).strip()
                if clean and clean not in snippets:
                    snippets.append(clean)
        except Exception:
            pass

    # 3. Wikipedia REST summary fallback for entity/topic queries
    if not snippets:
        try:
            search_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
                {
                    "action": "opensearch",
                    "search": q,
                    "limit": 1,
                    "namespace": 0,
                    "format": "json",
                }
            )
            res = _fetch_json(search_url, timeout=3.0)
            if isinstance(res, list) and len(res) >= 2 and res[1]:
                title = urllib.parse.quote(res[1][0].replace(" ", "_"))
                summary = _fetch_json(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}",
                    timeout=3.0,
                )
                if summary.get("extract"):
                    snippets.append(summary["extract"][:400])
        except Exception:
            pass

    if not snippets:
        return {"query": q, "results": [], "note": "No live results found."}
    return {"query": q, "results": snippets[:3]}


def execute_tool(name: str, arguments_json: str, fallback_text: str = "") -> str:
    """Dispatch a tool call by name and return a JSON string for the LLM."""
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except Exception:
        args = {}
    if not isinstance(args, dict):
        args = {}

    try:
        if name == "get_current_datetime":
            res = get_current_datetime(args.get("timezone_name", ""))
        elif name == "get_current_weather":
            loc = args.get("location") or args.get("city") or args.get("query") or fallback_text
            res = get_current_weather(loc)
        elif name == "web_search":
            q = args.get("query") or args.get("q") or fallback_text
            res = web_search(q)
        else:
            res = {"error": f"Unknown tool '{name}'"}
    except Exception as exc:  # never raise inside voice turn
        res = {"error": f"Tool execution failed: {exc}"}
    return json.dumps(res, ensure_ascii=False)
