# pipeline/text_cleaner.py

import re
import logging

logger = logging.getLogger(__name__)

# Section headings that signal important content
PRIORITY_KEYWORDS = [
    "name", "email", "phone", "mobile", "contact", "address",
    "education", "qualification", "academic",
    "experience", "employment", "work history", "career",
    "skills", "technical skills", "expertise", "competenc",
    "project", "internship",
    "certification", "certificate", "course",
    "summary", "objective", "profile", "about",
    "research", "publication",
]

# These sections are often near the END of long CVs — we always grab them
TAIL_KEYWORDS = [
    "skill", "technical skill", "expertise", "competenc",
    "certification", "certificate", "language",
    "award", "achievement", "honor",
]

LINES_AFTER_HEADING  = 10
ALWAYS_KEEP_FIRST_N  = 35    # contact info is almost always in first 35 lines
TAIL_LINES_TO_SCAN   = 80    # scan last N lines for skills/certs
TAIL_LINES_AFTER     = 15    # keep this many lines after a tail keyword


def clean_text(text: str) -> str:
    text = re.sub(r"(?m)^\s*(page\s*)?\d{1,3}\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?m)^[\s\-_=*~]{3,}$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def smart_truncate(text: str, max_chars: int = 5000) -> str:
    if len(text) <= max_chars:
        return text

    lines = text.split("\n")
    n     = len(lines)

    # ── PASS 1: head pass ──────────────────────────────────────
    # Always keep first N lines + lines near priority headings
    head_keep     = set()
    include_until = ALWAYS_KEEP_FIRST_N - 1

    for i, line in enumerate(lines):
        low = line.lower().strip()
        if any(kw in low for kw in PRIORITY_KEYWORDS):
            include_until = max(include_until, i + LINES_AFTER_HEADING)
        if i <= include_until:
            head_keep.add(i)
        # Stop scanning head once we've used half the budget
        if len(head_keep) * 50 > max_chars // 2:
            break

    # ── PASS 2: tail pass ──────────────────────────────────────
    # Scan the last TAIL_LINES_TO_SCAN lines for skills/certs
    # that often appear at the end of long academic CVs
    tail_keep      = set()
    tail_start     = max(0, n - TAIL_LINES_TO_SCAN)
    tail_until     = -1

    for i in range(tail_start, n):
        low = lines[i].lower().strip()
        if any(kw in low for kw in TAIL_KEYWORDS):
            tail_until = i + TAIL_LINES_AFTER
        if i <= tail_until:
            tail_keep.add(i)

    # ── COMBINE: head + tail, preserve order ──────────────────
    all_keep = sorted(head_keep | tail_keep)

    kept_lines  = []
    total_chars = 0

    for i in all_keep:
        line = lines[i]
        kept_lines.append(line)
        total_chars += len(line) + 1
        if total_chars >= max_chars:
            break

    result = "\n".join(kept_lines).strip()

    if len(result) < 500:
        logger.warning("Smart truncation returned < 500 chars, using hard truncate")
        result = text[:max_chars]

    logger.debug(f"Truncated: {len(text)} → {len(result)} chars")
    return result


def prepare_text_for_llm(raw_text: str, max_chars: int = 5000) -> str:
    cleaned   = clean_text(raw_text)
    truncated = smart_truncate(cleaned, max_chars)
    return truncated