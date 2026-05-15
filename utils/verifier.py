from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import requests
from duckduckgo_search import DDGS
from google import genai
from pydantic import BaseModel


_SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")
_WORD_PATTERN = re.compile(r"\b[a-zA-Z]{4,}\b")
_STOPWORDS = {
    "about",
    "after",
    "again",
    "against",
    "being",
    "between",
    "could",
    "first",
    "from",
    "have",
    "into",
    "latest",
    "might",
    "other",
    "reported",
    "should",
    "their",
    "there",
    "these",
    "those",
    "through",
    "under",
    "where",
    "which",
    "while",
    "would",
}
_NEGATIVE_CUES = {
    "false",
    "fake",
    "hoax",
    "misleading",
    "debunked",
    "debunk",
    "no evidence",
    "not true",
    "incorrect",
    "fabricated",
    "scam",
    "rumor",
}
_TRUSTED_DOMAINS = {
    "wikipedia.org": 1.0,
    "britannica.com": 0.95,
    "who.int": 1.0,
    "un.org": 1.0,
    "worldbank.org": 0.95,
    "imf.org": 0.95,
    "rbi.org.in": 1.0,
    "sec.gov": 1.0,
    "nih.gov": 1.0,
    "cdc.gov": 1.0,
    "gov.in": 0.95,
    "gov": 0.95,
    "edu": 0.9,
    "reuters.com": 0.88,
    "apnews.com": 0.88,
    "bbc.com": 0.85,
    "bbc.co.uk": 0.85,
}
_GEMINI_MODEL = "gemini-2.5-flash"


class GeminiVerdict(BaseModel):
    verdict: str
    confidence: float
    reason: str


def extract_core_claim(text: str) -> str:
    sentences = [part.strip() for part in _SENTENCE_PATTERN.split(text.strip()) if part.strip()]
    if not sentences:
        return text.strip()
    return " ".join(sentences[:2]).strip()


def extract_keywords(text: str) -> List[str]:
    candidates = [word.lower() for word in _WORD_PATTERN.findall(text)]
    keywords = []
    for word in candidates:
        if word in _STOPWORDS:
            continue
        if word not in keywords:
            keywords.append(word)
    return keywords[:8]


def _match_ratio(text: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    haystack = text.lower()
    hits = sum(1 for keyword in keywords if keyword in haystack)
    return hits / len(keywords)


def _domain_weight(url: str) -> float:
    hostname = urlparse(url).netloc.lower().replace("www.", "")
    for domain, weight in _TRUSTED_DOMAINS.items():
        if hostname == domain or hostname.endswith(f".{domain}"):
            return weight
    return 0.35


def _has_negative_cue(text: str) -> bool:
    haystack = text.lower()
    return any(cue in haystack for cue in _NEGATIVE_CUES)


def _wikipedia_source(claim: str, keywords: List[str]) -> List[Dict[str, Any]]:
    headers = {"User-Agent": "news-veracity-demo/1.0"}
    search_response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": claim,
            "utf8": 1,
            "format": "json",
            "srlimit": 1,
        },
        headers=headers,
        timeout=8,
    )
    search_response.raise_for_status()
    payload = search_response.json()
    items = payload.get("query", {}).get("search", [])
    sources = []
    for item in items[:1]:
        title = str(item.get("title", "")).strip()
        url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
        snippet = ""
        try:
            summary_response = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}",
                headers=headers,
                timeout=8,
            )
            summary_response.raise_for_status()
            summary_payload = summary_response.json()
            snippet = str(summary_payload.get("extract", "")).strip()
        except Exception:
            snippet = re.sub(r"<.*?>", "", str(item.get("snippet", "")).strip())
        combined = f"{title} {snippet}"
        sources.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet,
                "source_type": "wikipedia",
                "trust_weight": 1.0,
                "match_ratio": round(_match_ratio(combined, keywords), 4),
                "negative_signal": _has_negative_cue(combined),
            }
        )
    return sources


def _ddg_sources(claim: str, keywords: List[str]) -> List[Dict[str, Any]]:
    results = list(DDGS().text(claim, max_results=5))
    sources = []
    for item in results[:5]:
        title = str(item.get("title", "")).strip()
        snippet = str(item.get("body", "")).strip()
        url = str(item.get("href", "")).strip()
        combined = f"{title} {snippet}"
        trust_weight = _domain_weight(url)
        source_type = "trusted_web" if trust_weight >= 0.8 else "open_web"
        sources.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet,
                "source_type": source_type,
                "trust_weight": trust_weight,
                "match_ratio": round(_match_ratio(combined, keywords), 4),
                "negative_signal": _has_negative_cue(combined),
            }
        )
    return sources


def _rank_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        sources,
        key=lambda item: (
            item["trust_weight"] * item["match_ratio"],
            item["trust_weight"],
            not item["negative_signal"],
        ),
        reverse=True,
    )


def _score_sources(sources: List[Dict[str, Any]]) -> Tuple[str, float]:
    supportive_trusted = [
        item for item in sources if item["trust_weight"] >= 0.8 and item["match_ratio"] >= 0.35 and not item["negative_signal"]
    ]
    contradicting_trusted = [
        item for item in sources if item["trust_weight"] >= 0.8 and item["match_ratio"] >= 0.25 and item["negative_signal"]
    ]
    weak_support = [item for item in sources if item["match_ratio"] >= 0.35]

    if len(supportive_trusted) >= 1:
        avg_strength = sum(item["trust_weight"] * item["match_ratio"] for item in supportive_trusted) / len(supportive_trusted)
        return "SUPPORTED", min(1.0, round(0.7 + avg_strength * 0.3, 4))

    if len(contradicting_trusted) >= 1:
        avg_strength = sum(item["trust_weight"] * item["match_ratio"] for item in contradicting_trusted) / len(contradicting_trusted)
        return "UNSUPPORTED", max(0.0, round(0.2 - avg_strength * 0.1, 4))

    if weak_support:
        avg_strength = sum(item["trust_weight"] * item["match_ratio"] for item in weak_support) / len(weak_support)
        return "INCONCLUSIVE", round(min(0.65, 0.45 + avg_strength * 0.25), 4)

    return "INCONCLUSIVE", 0.5


def _heuristic_reason(verdict: str, sources: List[Dict[str, Any]]) -> str:
    if not sources:
        return "No strong supporting or contradicting evidence snippets were retrieved."
    if verdict == "SUPPORTED":
        return "Trusted evidence snippets overlap with the claim and do not contain contradiction cues."
    if verdict == "UNSUPPORTED":
        return "Trusted evidence snippets contain contradiction or debunk-style cues related to the claim."
    return "Available snippets are weak, sparse, or mixed, so the claim cannot be verified conservatively."


def _gemini_verdict(claim: str, sources: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or not sources:
        return None

    evidence_list = [
        {
            "title": source["title"],
            "url": source["url"],
            "snippet": source["snippet"],
            "source_type": source.get("source_type", "unknown"),
        }
        for source in sources
    ]
    prompt = f"""You are an evidence-based fact verification system.

Task:
Given a news claim and a set of web evidence snippets, determine whether the claim is:

1. SUPPORTED
2. UNSUPPORTED
3. INCONCLUSIVE

STRICT RULES:
- Use ONLY the provided evidence.
- Do NOT use prior knowledge.
- Do NOT hallucinate facts.
- If evidence is weak or conflicting -> return INCONCLUSIVE.
- Be conservative in judgment.

INPUT:
Claim:
"{claim}"

Evidence:
{json.dumps(evidence_list, ensure_ascii=False, indent=2)}

OUTPUT FORMAT (JSON ONLY):
{{
  "verdict": "SUPPORTED | UNSUPPORTED | INCONCLUSIVE",
  "confidence": 0.0 to 1.0,
  "reason": "short explanation based only on evidence"
}}"""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=_GEMINI_MODEL,
            contents=prompt,
            config={
                "temperature": 0.1,
                "response_mime_type": "application/json",
                "response_schema": GeminiVerdict,
            },
        )
        parsed = response.parsed
        if parsed is None:
            return None
        verdict = str(parsed.verdict).strip().upper()
        if verdict not in {"SUPPORTED", "UNSUPPORTED", "INCONCLUSIVE"}:
            return None
        confidence = float(max(0.0, min(1.0, parsed.confidence)))
        if verdict == "SUPPORTED":
            search_score = confidence
        elif verdict == "UNSUPPORTED":
            search_score = 1.0 - confidence
        else:
            search_score = 0.5
        return {
            "search_verdict": verdict,
            "search_score": round(search_score, 4),
            "verdict_confidence": round(confidence, 4),
            "reason": str(parsed.reason).strip(),
            "verification_provider": "gemini",
        }
    except Exception:
        return None


def verify_with_search(text: str) -> Dict[str, Any]:
    claim = extract_core_claim(text)
    keywords = extract_keywords(claim)
    if not claim:
        return {
            "search_verdict": "INCONCLUSIVE",
            "sources": [],
            "search_score": 0.5,
            "verdict_confidence": 0.5,
            "reason": "The claim text was empty after extraction.",
            "verification_provider": "none",
        }

    sources: List[Dict[str, Any]] = []
    try:
        sources.extend(_wikipedia_source(claim, keywords))
    except Exception:
        pass

    try:
        sources.extend(_ddg_sources(claim, keywords))
    except Exception:
        pass

    ranked_sources = _rank_sources(sources)[:3]
    gemini_result = _gemini_verdict(claim, ranked_sources)
    if gemini_result is not None:
        verdict = gemini_result["search_verdict"]
        score = gemini_result["search_score"]
        reason = gemini_result["reason"]
        provider = gemini_result["verification_provider"]
        verdict_confidence = gemini_result["verdict_confidence"]
    else:
        verdict, score = _score_sources(ranked_sources)
        reason = _heuristic_reason(verdict, ranked_sources)
        provider = "heuristic"
        verdict_confidence = score
    response_sources = [
        {
            "title": item["title"],
            "url": item["url"],
            "snippet": item["snippet"],
            "source_type": item["source_type"],
        }
        for item in ranked_sources
    ]
    return {
        "search_verdict": verdict,
        "sources": response_sources,
        "search_score": score,
        "verdict_confidence": verdict_confidence,
        "reason": reason,
        "verification_provider": provider,
    }
