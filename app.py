"""
AI-Based Language Translator (Flask App)

Features:
- GoogleTranslator with thread-safe TTL/LRU caching
- Per-client rate limiting and automatic 60-second cooldown for GoogleTranslator
- Automatic MyMemoryTranslator fallback (with cooldown on rate limits)
- Automatic LibreTranslate fallback across free community-hosted servers
- Paragraph-preserving text chunking for long inputs
- Structured error handling across translation and speech endpoints

How to run:
1. pip install -r requirements.txt
2. python app.py
3. Open http://127.0.0.1:5000 in Google Chrome or Microsoft Edge
"""

from collections import OrderedDict, deque
from io import BytesIO
import logging
import os
import re
import threading
import time

import requests

from deep_translator import GoogleTranslator, MyMemoryTranslator
from deep_translator.exceptions import (
    LanguageNotSupportedException,
    NotValidLength,
    RequestError,
    ServerException,
    TooManyRequests,
    TranslationNotFound,
)
from flask import Flask, jsonify, redirect, render_template, request, send_file, url_for
from gtts import gTTS

app = Flask(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ------------------------------------------------------------------
# SINGLE PLACE TO ADD OR REMOVE LANGUAGES
# Format:
#   "Language Name": {
#       "code": "google_and_gtts_code",
#       "speech": "browser_mic_locale",
#       "mymemory": "mymemory_locale",
#   }
# ------------------------------------------------------------------
LANGUAGES = {
    "English": {"code": "en", "speech": "en-IN", "mymemory": "en-IN"},
    "Telugu": {"code": "te", "speech": "te-IN", "mymemory": "te-IN"},
    "Hindi": {"code": "hi", "speech": "hi-IN", "mymemory": "hi-IN"},
    "Tamil": {"code": "ta", "speech": "ta-IN", "mymemory": "ta-IN"},
    "Kannada": {"code": "kn", "speech": "kn-IN", "mymemory": "kn-IN"},
    "Malayalam": {"code": "ml", "speech": "ml-IN", "mymemory": "ml-IN"},
}

# Four translation modes shown on the Home page (in exact display order)
MODES = {
    "text-to-speech": {
        "title": "Text → Speech",
        "description": "Type your text, choose the languages, translate, and listen to the voice.",
        "input_type": "text",
        "output_type": "speech",
        "source_label": "From Language",
        "target_label": "Voice Language",
    },
    "text-to-text": {
        "title": "Text → Text",
        "description": "Type your text, choose source and target languages, and read the translation.",
        "input_type": "text",
        "output_type": "text",
        "source_label": "From Language",
        "target_label": "To Language",
    },
    "speech-to-text": {
        "title": "Speech → Text",
        "description": "Speak using the microphone, then see the translated text.",
        "input_type": "speech",
        "output_type": "text",
        "source_label": "Speaking Language",
        "target_label": "To Language",
    },
    "speech-to-speech": {
        "title": "Speech → Speech",
        "description": "Speak using the microphone and hear the translation spoken aloud.",
        "input_type": "speech",
        "output_type": "speech",
        "source_label": "Speaking Language",
        "target_label": "Voice Language",
    },
}

# ------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------
GOOGLE_MAX_CHARS = 4500       # Safe margin below GoogleTranslator's 5000-char limit
MYMEMORY_MAX_CHARS = 450      # Safe margin below MyMemoryTranslator's 500-char limit
LIBRETRANSLATE_MAX_CHARS = 1500
MAX_INPUT_CHARS = 25000       # Prevent excessively large payloads

CACHE_MAX_SIZE = 256
CACHE_TTL_SECONDS = 3600      # 1 hour

RATE_LIMIT_MAX_REQUESTS = 15  # Max uncached translate requests per client per window
RATE_LIMIT_WINDOW_SECONDS = 60
GOOGLE_MIN_INTERVAL_SECONDS = 0.25  # Gentle pacing between Google requests
GOOGLE_COOLDOWN_SECONDS = 60        # Pause Google calls after a rate-limit error
MYMEMORY_COOLDOWN_SECONDS = 60      # Pause MyMemory calls after a rate-limit error

LIBRETRANSLATE_TIMEOUT = (3.0, 6.0)  # (connect, read) seconds per server
LIBRETRANSLATE_LANG_CACHE_TTL = 3600
LIBRETRANSLATE_RATE_COOLDOWN_SECONDS = 60
LIBRETRANSLATE_FAIL_COOLDOWN_SECONDS = 120
DEFAULT_LIBRETRANSLATE_SERVERS = (
    "https://translate.fedilab.app",
    "https://translate.cutie.dating",
    "https://translate.terraprint.co",
    "https://lt.psf.lt",
    "https://trans.zillyhuhn.com",
)
LIBRETRANSLATE_SERVERS = tuple(
    s.strip().rstrip("/")
    for s in os.environ.get(
        "LIBRETRANSLATE_SERVERS",
        ",".join(DEFAULT_LIBRETRANSLATE_SERVERS),
    ).split(",")
    if s.strip()
)

# ------------------------------------------------------------------
# THREAD-SAFE STATE (CACHE, RATE LIMITER, PROVIDER COOLDOWNS)
# ------------------------------------------------------------------
_state_lock = threading.Lock()
_translation_cache: OrderedDict[tuple[str, str, str], dict] = OrderedDict()
_request_history: dict[str, deque[float]] = {}
_google_cooldown_until: float = 0.0
_mymemory_cooldown_until: float = 0.0
_last_google_request_at: float = 0.0
_libre_server_cooldowns: dict[str, float] = {}
_libre_languages_cache: dict[str, tuple[float, dict[str, set[str] | None]]] = {}


class TranslationServiceError(Exception):
    """Raised when translation cannot be completed with a user-safe HTTP status."""

    def __init__(self, message: str, status_code: int = 502, retry_after: int | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after


# ------------------------------------------------------------------
# CACHE HELPERS
# ------------------------------------------------------------------
def _cache_get(source_code: str, target_code: str, text: str) -> dict | None:
    """Return cached translation entry if present and not expired."""
    key = (source_code, target_code, text)
    now = time.monotonic()
    with _state_lock:
        entry = _translation_cache.get(key)
        if entry is None:
            return None
        if now >= entry["expires_at"]:
            del _translation_cache[key]
            return None
        _translation_cache.move_to_end(key)
        return entry


def _cache_set(source_code: str, target_code: str, text: str, translated: str, provider: str) -> None:
    """Store a successful translation in the bounded TTL/LRU cache."""
    if not translated:
        return
    key = (source_code, target_code, text)
    now = time.monotonic()
    with _state_lock:
        _translation_cache[key] = {
            "text": translated,
            "provider": provider,
            "expires_at": now + CACHE_TTL_SECONDS,
        }
        _translation_cache.move_to_end(key)
        while len(_translation_cache) > CACHE_MAX_SIZE:
            _translation_cache.popitem(last=False)


# ------------------------------------------------------------------
# RATE LIMITING & COOLDOWN HELPERS
# ------------------------------------------------------------------
def _check_rate_limit(client_id: str) -> tuple[bool, int]:
    """Check and record a request in the client's sliding window.

    Returns (allowed, retry_after_seconds).
    """
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    with _state_lock:
        history = _request_history.setdefault(client_id, deque())
        while history and history[0] <= cutoff:
            history.popleft()

        if len(history) >= RATE_LIMIT_MAX_REQUESTS:
            retry_after = max(1, int(RATE_LIMIT_WINDOW_SECONDS - (now - history[0])) + 1)
            return False, retry_after

        history.append(now)
        return True, 0


def _google_cooldown_remaining() -> int:
    """Return remaining seconds of the GoogleTranslator cooldown, or 0 if ready."""
    with _state_lock:
        remaining = _google_cooldown_until - time.monotonic()
        return max(0, int(remaining) + (1 if remaining % 1 > 0 else 0))


def _trigger_google_cooldown() -> None:
    """Disable GoogleTranslator calls for GOOGLE_COOLDOWN_SECONDS."""
    global _google_cooldown_until
    with _state_lock:
        _google_cooldown_until = time.monotonic() + GOOGLE_COOLDOWN_SECONDS
    logger.warning(
        "GoogleTranslator rate limit hit. Entering %s-second cooldown; falling back to MyMemoryTranslator.",
        GOOGLE_COOLDOWN_SECONDS,
    )


def _mymemory_cooldown_remaining() -> int:
    """Return remaining seconds of the MyMemoryTranslator cooldown, or 0 if ready."""
    with _state_lock:
        remaining = _mymemory_cooldown_until - time.monotonic()
        return max(0, int(remaining) + (1 if remaining % 1 > 0 else 0))


def _trigger_mymemory_cooldown() -> None:
    """Disable MyMemoryTranslator calls for MYMEMORY_COOLDOWN_SECONDS."""
    global _mymemory_cooldown_until
    with _state_lock:
        _mymemory_cooldown_until = time.monotonic() + MYMEMORY_COOLDOWN_SECONDS
    logger.warning(
        "MyMemoryTranslator rate limit hit. Entering %s-second cooldown; falling back to LibreTranslate.",
        MYMEMORY_COOLDOWN_SECONDS,
    )


def _libre_cooldown_remaining(server_url: str) -> int:
    """Return remaining cooldown seconds for a LibreTranslate server, or 0 if ready."""
    with _state_lock:
        until = _libre_server_cooldowns.get(server_url, 0.0)
        remaining = until - time.monotonic()
        return max(0, int(remaining) + (1 if remaining % 1 > 0 else 0))


def _trigger_libre_cooldown(server_url: str, seconds: int, reason: str) -> None:
    """Temporarily skip a failed or rate-limited LibreTranslate server."""
    with _state_lock:
        _libre_server_cooldowns[server_url] = time.monotonic() + seconds
    logger.warning(
        "LibreTranslate server %s paused for %ss (%s).",
        server_url,
        seconds,
        reason,
    )


def _pace_google_request() -> None:
    """Ensure a minimum interval between consecutive GoogleTranslator calls."""
    global _last_google_request_at
    sleep_for = 0.0
    with _state_lock:
        now = time.monotonic()
        elapsed = now - _last_google_request_at
        if elapsed < GOOGLE_MIN_INTERVAL_SECONDS:
            sleep_for = GOOGLE_MIN_INTERVAL_SECONDS - elapsed
            _last_google_request_at = now + sleep_for
        else:
            _last_google_request_at = now
    if sleep_for > 0:
        time.sleep(sleep_for)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect rate-limit errors even when raised as a generic exception."""
    if isinstance(exc, TooManyRequests):
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("429", "too many requests", "rate limit", "quota exceeded"))


# ------------------------------------------------------------------
# TEXT CHUNKING HELPERS
# ------------------------------------------------------------------
def split_text_into_chunks(text: str, max_chars: int) -> list[str]:
    """Split a paragraph into chunks no larger than max_chars.

    Prefers splitting on sentence boundaries, then word boundaries, and only
    slices mid-word when a single token exceeds max_chars.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?।])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) <= max_chars:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sentence
            continue

        # Flush what we have before splitting an oversized sentence
        if current:
            chunks.append(current)
            current = ""

        # Split oversized sentence by words
        words = sentence.split()
        for word in words:
            if len(word) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                for start in range(0, len(word), max_chars):
                    chunks.append(word[start:start + max_chars])
                continue

            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = word

    if current:
        chunks.append(current)

    return chunks


# ------------------------------------------------------------------
# TRANSLATION PROVIDERS
# ------------------------------------------------------------------
# Unicode script ranges for lightweight script verification (no extra libraries)
_SCRIPT_RANGES = {
    "en": re.compile(r"[A-Za-z]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
    "ml": re.compile(r"[\u0D00-\u0D7F]"),
}
_CODE_TO_LANG_NAME = {info["code"]: name for name, info in LANGUAGES.items()}

# ------------------------------------------------------------------
# GEMINI AI TRANSLATION
# ------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT = 30


def _translate_chunk_gemini(
    chunk: str,
    source_name: str,
    target_name: str,
    auto_detect: bool = False,
) -> str:
    """Translate text using the Gemini API."""

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    source_instruction = (
        "Automatically identify the input language"
        if auto_detect
        else f"The source language is {source_name}"
    )

    prompt = f"""
You are a professional language translator.

{source_instruction}.
Translate the following text into {target_name}.

Rules:
- Return only the translated text.
- Do not explain anything.
- Preserve the original meaning.
- Preserve paragraph breaks.
- Use natural, grammatically correct language.
- Do not add extra information.

Text:
{chunk}
"""

    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        json={
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1
            }
        },
        timeout=GEMINI_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()

    translated = (
        data["candidates"][0]["content"]["parts"][0]["text"].strip()
    )

    if not translated:
        raise RuntimeError("Gemini returned an empty translation.")

    return translated
def _detect_dominant_script(text: str) -> str | None:
    """Return the language code whose script accounts for the most letters in text."""
    counts: dict[str, int] = {}
    for code, pattern in _SCRIPT_RANGES.items():
        found = len(pattern.findall(text))
        if found > 0:
            counts[code] = found
    if not counts:
        return None
    return max(counts, key=counts.get)


def _translate_chunk_google(chunk: str, source_code: str, target_code: str) -> str:
    """Translate a single Google-sized chunk using GoogleTranslator."""
    _pace_google_request()
    result = GoogleTranslator(source=source_code, target=target_code).translate(chunk)
    if not result or not isinstance(result, str):
        raise TranslationNotFound("GoogleTranslator returned an empty translation.")
    return result.strip()


def _translate_chunk_mymemory(chunk: str, source_name: str, target_name: str) -> str:
    """Translate a chunk using MyMemoryTranslator, sub-chunking to its 500-char limit."""
    source_locale = LANGUAGES[source_name].get("mymemory", LANGUAGES[source_name]["speech"])
    target_locale = LANGUAGES[target_name].get("mymemory", LANGUAGES[target_name]["speech"])

    sub_chunks = split_text_into_chunks(chunk, MYMEMORY_MAX_CHARS)
    translated_parts: list[str] = []

    translator = MyMemoryTranslator(source=source_locale, target=target_locale)
    for sub_chunk in sub_chunks:
        result = translator.translate(sub_chunk)
        if not result or not isinstance(result, str):
            raise TranslationNotFound("MyMemoryTranslator returned an empty translation.")
        translated_parts.append(result.strip())

    return " ".join(translated_parts)


def _get_libre_supported_languages(server_url: str) -> dict[str, set[str] | None]:
    """Fetch and cache supported language codes (and targets) for a LibreTranslate server."""
    now = time.monotonic()
    with _state_lock:
        cached = _libre_languages_cache.get(server_url)
        if cached is not None and now < cached[0]:
            return cached[1]

    resp = requests.get(f"{server_url}/languages", timeout=LIBRETRANSLATE_TIMEOUT)
    if resp.status_code == 429:
        raise TooManyRequests()
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        raise ValueError("Unexpected /languages response from LibreTranslate.")

    supported: dict[str, set[str] | None] = {}
    for item in data:
        if not isinstance(item, dict) or not item.get("code"):
            continue
        code = str(item["code"]).lower()
        targets = item.get("targets")
        supported[code] = {str(t).lower() for t in targets} if isinstance(targets, list) else None

    with _state_lock:
        _libre_languages_cache[server_url] = (time.monotonic() + LIBRETRANSLATE_LANG_CACHE_TTL, supported)
    return supported


def _libre_supports_pair(server_url: str, source_code: str, target_code: str) -> bool:
    """Check whether a LibreTranslate server supports the requested language pair."""
    supported = _get_libre_supported_languages(server_url)
    target_l = target_code.lower()
    if target_l not in supported:
        return False

    if source_code == "auto":
        # Allow auto-detect if any supported language can translate to target_l
        return any(targets is None or target_l in targets for targets in supported.values())

    source_l = source_code.lower()
    if source_l not in supported:
        return False

    targets = supported[source_l]
    return targets is None or target_l in targets


def _translate_chunk_libretranslate(chunk: str, source_code: str, target_code: str) -> str:
    """Translate a chunk using free community-hosted LibreTranslate servers.

    Skips servers on cooldown, checks language pair support, and pauses failed
    or rate-limited servers so they are not called repeatedly.
    """
    sub_chunks = split_text_into_chunks(chunk, LIBRETRANSLATE_MAX_CHARS)
    last_rate_limit = False
    last_error: Exception | None = None

    for server_url in LIBRETRANSLATE_SERVERS:
        if _libre_cooldown_remaining(server_url) > 0:
            continue

        try:
            if not _libre_supports_pair(server_url, source_code, target_code):
                logger.info(
                    "Skipping LibreTranslate %s: pair %s -> %s not supported.",
                    server_url,
                    source_code,
                    target_code,
                )
                continue

            translated_parts: list[str] = []
            for sub_chunk in sub_chunks:
                resp = requests.post(
                    f"{server_url}/translate",
                    json={
                        "q": sub_chunk,
                        "source": source_code,
                        "target": target_code,
                        "format": "text",
                    },
                    headers={"Accept": "application/json"},
                    timeout=LIBRETRANSLATE_TIMEOUT,
                )
                if resp.status_code == 429:
                    last_rate_limit = True
                    _trigger_libre_cooldown(server_url, LIBRETRANSLATE_RATE_COOLDOWN_SECONDS, "HTTP 429 rate-limited")
                    raise TooManyRequests()
                if resp.status_code in (401, 403):
                    _trigger_libre_cooldown(server_url, LIBRETRANSLATE_FAIL_COOLDOWN_SECONDS, f"HTTP {resp.status_code} API key required")
                    raise PermissionError(f"API key required ({resp.status_code})")
                if resp.status_code >= 500:
                    _trigger_libre_cooldown(server_url, LIBRETRANSLATE_FAIL_COOLDOWN_SECONDS, f"HTTP {resp.status_code}")
                    raise ServerException(f"LibreTranslate server error {resp.status_code}")
                resp.raise_for_status()

                payload = resp.json()
                translated_piece = (payload.get("translatedText") or "").strip() if isinstance(payload, dict) else ""
                if not translated_piece:
                    raise TranslationNotFound("LibreTranslate returned an empty translation.")
                translated_parts.append(translated_piece)

            return " ".join(translated_parts)
        except TooManyRequests as exc:
            last_rate_limit = True
            last_error = exc
        except requests.Timeout as exc:
            last_error = exc
            _trigger_libre_cooldown(server_url, LIBRETRANSLATE_FAIL_COOLDOWN_SECONDS, "timeout")
        except requests.RequestException as exc:
            last_error = exc
            _trigger_libre_cooldown(server_url, LIBRETRANSLATE_FAIL_COOLDOWN_SECONDS, f"request error: {exc}")
        except Exception as exc:
            last_error = exc
            if _libre_cooldown_remaining(server_url) == 0:
                _trigger_libre_cooldown(server_url, LIBRETRANSLATE_FAIL_COOLDOWN_SECONDS, str(exc))

    if last_rate_limit and not isinstance(last_error, requests.RequestException):
        raise TooManyRequests()
    if last_error is not None:
        raise last_error
    raise ServerException("No available LibreTranslate server supports this language pair.")


def _translate_chunk_with_fallback(
    chunk: str,
    source_name: str,
    target_name: str,
    google_source_override: str | None = None,
) -> tuple[str, str, bool]:
    """Translate one chunk using cache, GoogleTranslator, MyMemoryTranslator, then LibreTranslate.

    Returns (translated_text, provider, from_cache).
    """
    source_code = LANGUAGES[source_name]["code"]
    target_code = LANGUAGES[target_name]["code"]
    effective_google_source = google_source_override or source_code

    cached = _cache_get(effective_google_source, target_code, chunk)
    if cached is not None:
        return cached["text"], cached["provider"], True
    # Tier 1: Gemini AI
    try:
        translated = _translate_chunk_gemini(
            chunk,
            source_name,
            target_name,
            auto_detect=(google_source_override == "auto"),
        )

        translated_script = _detect_dominant_script(translated)

        if translated_script is None or translated_script == target_code:
            _cache_set(effective_google_source, target_code, chunk, translated, "gemini")
            return translated, "gemini", False

        logger.warning("Gemini returned an unexpected language. Trying fallback providers.")

    except Exception as exc:
        logger.warning("Gemini failed (%s); trying fallback providers.", exc)
    cooldown = _google_cooldown_remaining()
    google_error: Exception | None = None

    if cooldown == 0:
        try:
            translated = _translate_chunk_google(chunk, effective_google_source, target_code)
            translated_script = _detect_dominant_script(translated)
            if translated_script is not None and translated_script == target_code:
                _cache_set(effective_google_source, target_code, chunk, translated, "google")
            else:
                logger.warning(
                    "Skipping cache: Google result script '%s' did not match target '%s'.",
                    translated_script,
                    target_code,
                )
            return translated, "google", False
        except LanguageNotSupportedException as exc:
            raise TranslationServiceError(f"Unsupported language pair: {exc}", status_code=400) from exc
        except NotValidLength as exc:
            raise TranslationServiceError(f"Text length is not valid for translation: {exc}", status_code=400) from exc
        except Exception as exc:
            google_error = exc
            if _is_rate_limit_error(exc):
                _trigger_google_cooldown()
            else:
                logger.warning("GoogleTranslator failed (%s); falling back to MyMemoryTranslator.", exc)
    else:
        logger.info("GoogleTranslator in cooldown (%ss left); using MyMemoryTranslator.", cooldown)

    # Tier 2: Automatic fallback to MyMemoryTranslator
    fallback_source_name = source_name
    if google_source_override == "auto":
        detected = _detect_dominant_script(chunk)
        if detected in _CODE_TO_LANG_NAME and detected != target_code:
            fallback_source_name = _CODE_TO_LANG_NAME[detected]

    mymemory_error: Exception | None = None
    mymemory_cooldown = _mymemory_cooldown_remaining()
    if mymemory_cooldown == 0:
        try:
            translated = _translate_chunk_mymemory(chunk, fallback_source_name, target_name)
            translated_script = _detect_dominant_script(translated)
            if translated_script is not None and translated_script == target_code:
                _cache_set(effective_google_source, target_code, chunk, translated, "mymemory")
            else:
                logger.warning(
                    "Skipping cache: MyMemory result script '%s' did not match target '%s'.",
                    translated_script,
                    target_code,
                )
            return translated, "mymemory", False
        except LanguageNotSupportedException as exc:
            mymemory_error = exc
            logger.warning("MyMemoryTranslator does not support pair (%s); trying LibreTranslate.", exc)
        except Exception as exc:
            mymemory_error = exc
            if _is_rate_limit_error(exc):
                _trigger_mymemory_cooldown()
            else:
                logger.warning("MyMemoryTranslator failed (%s); falling back to LibreTranslate.", exc)
    else:
        logger.info("MyMemoryTranslator in cooldown (%ss left); using LibreTranslate.", mymemory_cooldown)

    # Tier 3: Automatic fallback to free community-hosted LibreTranslate servers
    libre_source_code = (
        LANGUAGES[fallback_source_name]["code"]
        if fallback_source_name in LANGUAGES
        else effective_google_source
    )
    try:
        translated = _translate_chunk_libretranslate(chunk, libre_source_code, target_code)
        translated_script = _detect_dominant_script(translated)
        if translated_script is not None and translated_script == target_code:
            _cache_set(effective_google_source, target_code, chunk, translated, "libretranslate")
        else:
            logger.warning(
                "Skipping cache: LibreTranslate result script '%s' did not match target '%s'.",
                translated_script,
                target_code,
            )
        return translated, "libretranslate", False
    except Exception as libre_exc:
        logger.error("LibreTranslate fallback failed: %s", libre_exc)
        any_rate_limit = (
            _is_rate_limit_error(libre_exc)
            or (mymemory_error and _is_rate_limit_error(mymemory_error))
            or (google_error and _is_rate_limit_error(google_error))
            or cooldown > 0
            or mymemory_cooldown > 0
        )
        if any_rate_limit:
            retry_after = max(
                1,
                min(
                    x
                    for x in (
                        _google_cooldown_remaining() or GOOGLE_COOLDOWN_SECONDS,
                        _mymemory_cooldown_remaining() or MYMEMORY_COOLDOWN_SECONDS,
                    )
                ),
            )
            raise TranslationServiceError(
                f"All translation providers are temporarily rate-limited or busy. Please wait {retry_after} seconds and try again.",
                status_code=429,
                retry_after=retry_after,
            ) from libre_exc
        if isinstance(libre_exc, (RequestError, ServerException, requests.RequestException)) or isinstance(
            mymemory_error, (RequestError, ServerException)
        ) or isinstance(google_error, (RequestError, ServerException)):
            raise TranslationServiceError(
                "Translation services are temporarily unavailable. Please try again shortly.",
                status_code=503,
            ) from libre_exc
        raise TranslationServiceError(
            "Translation failed across all providers. Please try again.",
            status_code=502,
        ) from libre_exc


def translate_with_resilience(text: str, source_name: str, target_name: str) -> dict:
    """Translate full text (including multi-paragraph input) with caching and fallback."""
    source_code = LANGUAGES[source_name]["code"]
    target_code = LANGUAGES[target_name]["code"]

    if source_code == target_code:
        return {
            "translated_text": text,
            "source_code": source_code,
            "target_code": target_code,
            "provider": "none",
            "cached": False,
            "warning": None,
        }

    # If the input script clearly contradicts the selected source (e.g., speech recognition
    # returned Tamil script when Telugu was selected), auto-detect the source while strictly
    # keeping the user's selected target language.
    input_script = _detect_dominant_script(text)
    google_source_override: str | None = None
    warning_message: str | None = None
    if input_script is not None and input_script != source_code:
        detected_name = _CODE_TO_LANG_NAME.get(input_script, input_script)
        logger.warning(
            "Input text script looks like %s (%s), but selected source is %s (%s). "
            "Using source='auto' while keeping target=%s (%s).",
            detected_name,
            input_script,
            source_name,
            source_code,
            target_name,
            target_code,
        )
        google_source_override = "auto"

    # Preserve paragraph breaks while chunking each paragraph safely
    segments = re.split(r"(\n+)", text)
    translated_segments: list[str] = []
    providers_used: list[str] = []
    all_from_cache = True
    any_chunk = False

    for segment in segments:
        if not segment:
            continue
        if segment.startswith("\n"):
            translated_segments.append(segment)
            continue

        stripped = segment.strip()
        if not stripped:
            translated_segments.append(segment)
            continue

        chunks = split_text_into_chunks(stripped, GOOGLE_MAX_CHARS)
        translated_chunks: list[str] = []
        for chunk in chunks:
            any_chunk = True
            translated_chunk, provider, from_cache = _translate_chunk_with_fallback(
                chunk,
                source_name,
                target_name,
                google_source_override=google_source_override,
            )
            translated_chunks.append(translated_chunk)
            if provider not in providers_used:
                providers_used.append(provider)
            if not from_cache:
                all_from_cache = False

        translated_segments.append(" ".join(translated_chunks))

    translated_text = "".join(translated_segments).strip()
    output_script = _detect_dominant_script(translated_text) if translated_text else None
    if output_script is not None and output_script != target_code:
        output_lang = _CODE_TO_LANG_NAME.get(output_script, output_script)
        warning_message = (
            f"Warning: translated text appears to be in {output_lang} instead of {target_name}. "
            "Please check the input text and selected languages."
        )
        logger.warning(
            "Translation script mismatch: requested %s (%s) -> %s (%s), got script '%s'.",
            source_name,
            source_code,
            target_name,
            target_code,
            output_script,
        )

    if len(providers_used) == 1:
        provider_label = providers_used[0]
    elif len(providers_used) > 1:
        provider_label = "+".join(providers_used)
    else:
        provider_label = "none"

    return {
        "translated_text": translated_text,
        "source_code": source_code,
        "target_code": target_code,
        "provider": provider_label,
        "cached": any_chunk and all_from_cache,
        "warning": warning_message,
    }


# ------------------------------------------------------------------
# ROUTES
# ------------------------------------------------------------------
@app.route("/")
def home():
    """Render the home page with the four translation mode buttons."""
    return render_template("index.html", modes=MODES)


@app.route("/translator/<mode>")
def translator_page(mode: str):
    """Render the translation page tailored to the selected mode."""
    if mode not in MODES:
        return redirect(url_for("home"))
    return render_template(
        "translator.html",
        mode_key=mode,
        mode=MODES[mode],
        languages=LANGUAGES,
    )


@app.route("/translate", methods=["POST"])
def translate_text():
    """Translate text from the source language to the target language."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400

    raw_text = data.get("text")
    if not isinstance(raw_text, str):
        return jsonify({"error": "Please enter valid text to translate."}), 400

    text = raw_text.strip()
    raw_source = data.get("source", "English")
    raw_target = data.get("target", "Telugu")
    source_name = raw_source.strip() if isinstance(raw_source, str) else ""
    target_name = raw_target.strip() if isinstance(raw_target, str) else ""

    if not text:
        return jsonify({"error": "Please enter some text to translate."}), 400

    if len(text) > MAX_INPUT_CHARS:
        return jsonify({
            "error": f"Text is too long (maximum {MAX_INPUT_CHARS} characters)."
        }), 400

    if source_name not in LANGUAGES or target_name not in LANGUAGES:
        return jsonify({"error": "Selected language is not supported."}), 400

    source_code = LANGUAGES[source_name]["code"]
    target_code = LANGUAGES[target_name]["code"]
    logger.info(
        "Translate request: %s (%s) -> %s (%s), chars=%d",
        source_name,
        source_code,
        target_name,
        target_code,
        len(text),
    )

    # Return immediately for identical languages or full-text cache hits without consuming rate limit
    if source_code != target_code:
        cached = _cache_get(source_code, target_code, text)
        if cached is not None:
            cached_script = _detect_dominant_script(cached["text"])
            if cached_script is None or cached_script == target_code:
                logger.info(
                    "Translate cache hit: %s (%s) -> %s (%s), provider=%s",
                    source_name,
                    source_code,
                    target_name,
                    target_code,
                    cached["provider"],
                )
                return jsonify({
                    "translated_text": cached["text"],
                    "source_code": source_code,
                    "target_code": target_code,
                    "provider": cached["provider"],
                    "cached": True,
                    "warning": None,
                })

        client_id = request.remote_addr or "local"
        allowed, retry_after = _check_rate_limit(client_id)
        if not allowed:
            response = jsonify({
                "error": f"Too many requests. Please wait {retry_after} seconds before translating again.",
                "retry_after": retry_after,
            })
            response.status_code = 429
            response.headers["Retry-After"] = str(retry_after)
            return response

    try:
        result = translate_with_resilience(text, source_name, target_name)
        logger.info(
            "Translate done: %s (%s) -> %s (%s), provider=%s, cached=%s, warning=%s",
            source_name,
            source_code,
            target_name,
            target_code,
            result["provider"],
            result["cached"],
            bool(result.get("warning")),
        )
        # Only cache full-text result when output script matches target language
        if (
            source_code != target_code
            and result["translated_text"]
            and not result.get("warning")
        ):
            _cache_set(source_code, target_code, text, result["translated_text"], result["provider"])
        return jsonify(result)
    except TranslationServiceError as exc:
        payload = {"error": exc.message}
        if exc.retry_after is not None:
            payload["retry_after"] = exc.retry_after
        response = jsonify(payload)
        response.status_code = exc.status_code
        if exc.retry_after is not None:
            response.headers["Retry-After"] = str(exc.retry_after)
        return response
    except Exception as exc:
        logger.exception("Unexpected error during translation: %s", exc)
        return jsonify({"error": "An unexpected error occurred during translation."}), 500


@app.route("/speak", methods=["POST"])
def speak_text():
    """Convert text into MP3 audio using gTTS and stream it back to HTML <audio>."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400

    raw_text = data.get("text")
    if not isinstance(raw_text, str):
        return jsonify({"error": "There is no valid text to read aloud."}), 400

    text = raw_text.strip()
    raw_target = data.get("language", "English")
    target_name = raw_target.strip() if isinstance(raw_target, str) else ""

    if not text:
        return jsonify({"error": "There is no text to read aloud."}), 400

    if len(text) > MAX_INPUT_CHARS:
        return jsonify({
            "error": f"Text is too long for audio playback (maximum {MAX_INPUT_CHARS} characters)."
        }), 400

    if target_name not in LANGUAGES:
        return jsonify({"error": "Selected language is not supported."}), 400

    lang_code = LANGUAGES[target_name]["code"]
    logger.info("Generating gTTS audio: %s (%s), chars=%d", target_name, lang_code, len(text))

    try:
        # Save MP3 in memory (no extra temporary files created on disk)
        audio_buffer = BytesIO()
        tts = gTTS(text=text, lang=lang_code, slow=False)
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        return send_file(
            audio_buffer,
            mimetype="audio/mpeg",
            download_name="translation.mp3",
        )
    except Exception as exc:
        logger.exception("Audio generation failed: %s", exc)
        return jsonify({"error": f"Audio generation failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=True)
