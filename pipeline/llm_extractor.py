# pipeline/llm_extractor.py

import re
import json
import logging
import requests

from config import LLM_MODEL, LLM_BASE_URL, LLM_TEMPERATURE, LLM_MAX_RETRIES
from pipeline.validator import (
    ResumeData, EducationEntry, ExperienceEntry,
    ProjectEntry, CertificationEntry,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a resume data extractor. You output ONLY raw JSON.
Never write explanations. Never write markdown. Never write ```json.
Just output the JSON object and nothing else."""


def build_prompt(resume_text: str) -> str:
    return f"""Extract resume information and return ONLY a JSON object.

Start your response with {{ and end with }}. Nothing before or after.

Use this exact structure:
{{
  "full_name": null,
  "email": null,
  "phone": null,
  "linkedin_url": null,
  "github_url": null,
  "location": null,
  "summary": null,
  "skills": [],
  "education": [
    {{
      "degree": null,
      "institution": null,
      "field_of_study": null,
      "graduation_year": null,
      "cgpa": null
    }}
  ],
  "experience": [
    {{
      "job_title": null,
      "company_name": null,
      "start_date": null,
      "end_date": null,
      "description": []
    }}
  ],
  "projects": [
    {{
      "project_name": null,
      "description": null,
      "technologies_used": null
    }}
  ],
  "certifications": [
    {{
      "certification_name": null,
      "issuing_organization": null,
      "issue_date": null
    }}
  ]
}}

Rules:
- Use null for missing string fields
- Use [] for missing list fields
- Extract ALL education entries you find
- Extract ALL experience/job entries you find
- Do not add any text before or after the JSON

RESUME:
{resume_text}

JSON output:"""


# ============================================================
# JSON EXTRACTION — 5 strategies
# ============================================================

def extract_json_from_response(text: str) -> dict | None:
    if not text or not text.strip():
        return None
    text = text.strip()

    # Strategy 1: direct parse
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Strategy 2: strip markdown fences
    stripped = re.sub(r"^```(?:json)?\s*", "", text)
    stripped = re.sub(r"\s*```$", "", stripped).strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Strategy 3: find first { and last }
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # Strategy 4: fix common LLM JSON mistakes then parse
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)  # trailing commas
        candidate = re.sub(r":\s*'([^']*)'", r': "\1"', candidate)  # single quotes
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # Strategy 5: balance braces and close incomplete JSON
    if start != -1:
        candidate = text[start:]
        opens  = candidate.count("{")
        closes = candidate.count("}")
        if opens > closes:
            candidate += "}" * (opens - closes)
        arr_opens  = candidate.count("[")
        arr_closes = candidate.count("]")
        if arr_opens > arr_closes:
            candidate += "]" * (arr_opens - arr_closes)
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                logger.debug("JSON recovered via brace-balancing")
                return data
        except json.JSONDecodeError:
            pass

    return None


# ============================================================
# REGEX FALLBACK — extract fields directly from raw LLM text
# Used when JSON parsing fails completely but LLM returned
# something useful (e.g. a partial response or plain text)
# ============================================================

def regex_fallback(raw_text: str, resume_text: str) -> ResumeData | None:
    """
    Last resort: use regex on the original resume text to pull
    out at least the basic contact fields so the file doesn't
    fail completely.
    """
    logger.info("Attempting regex fallback extraction from resume text")

    data: dict = {}

    # Email
    email = re.search(r"[\w.\-+]+@[\w.\-]+\.\w{2,}", resume_text)
    if email:
        data["email"] = email.group(0)

    # Phone — Indian mobile / international formats
    phone = re.search(
        r"(?:\+91[\s\-]?)?[6-9]\d{9}|"
        r"\+?\d[\d\s\-().]{8,15}\d",
        resume_text
    )
    if phone:
        data["phone"] = phone.group(0).strip()

    # Name — first non-empty line that looks like a name
    # (2-4 words, all title-case or upper-case, no digits)
    for line in resume_text.split("\n")[:20]:
        line = line.strip()
        if not line or any(c.isdigit() for c in line):
            continue
        words = line.split()
        if 2 <= len(words) <= 5 and all(w[0].isupper() for w in words if w):
            # Skip obvious non-names
            skip = {"curriculum","vitae","resume","cv","page","dear","to","the"}
            if not any(w.lower() in skip for w in words):
                data["full_name"] = line
                break

    # LinkedIn
    linkedin = re.search(r"linkedin\.com/in/[\w\-]+", resume_text, re.IGNORECASE)
    if linkedin:
        data["linkedin_url"] = linkedin.group(0)

    # GitHub
    github = re.search(r"github\.com/[\w\-]+", resume_text, re.IGNORECASE)
    if github:
        data["github_url"] = github.group(0)

    if not data:
        return None

    try:
        return ResumeData(**data)
    except Exception:
        return None


# ============================================================
# CALL OLLAMA
# ============================================================

def call_ollama(prompt: str) -> str:
    url  = f"{LLM_BASE_URL}/api/generate"
    body = {
        "model":  LLM_MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": LLM_TEMPERATURE,
            "num_predict": 2048,
        },
    }
    response = requests.post(url, json=body, timeout=180)
    response.raise_for_status()
    return response.json().get("response", "").strip()


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def extract_resume_data(clean_text: str) -> ResumeData | None:
    prompt = build_prompt(clean_text)

    for attempt in range(1, LLM_MAX_RETRIES + 1):
        logger.info(f"LLM call attempt {attempt}/{LLM_MAX_RETRIES}")

        try:
            raw = call_ollama(prompt)
        except requests.RequestException as e:
            logger.error(f"Ollama unreachable: {e}")
            return None

        if not raw:
            logger.warning(f"Attempt {attempt}: empty response")
            continue

        # Log full raw response for debugging failed cases
        logger.debug(f"Raw LLM response:\n{raw[:500]}")

        parsed = extract_json_from_response(raw)

        if parsed is not None:
            try:
                resume = ResumeData(**parsed)
                logger.info(
                    f"Success on attempt {attempt} "
                    f"(confidence={resume.confidence_score()}, "
                    f"skills={len(resume.skills)}, "
                    f"edu={len(resume.education)}, "
                    f"exp={len(resume.experience)})"
                )
                return resume
            except Exception as e:
                logger.warning(f"Pydantic validation failed: {e}")
                safe = {k: v for k, v in parsed.items() if k in ResumeData.model_fields}
                try:
                    resume = ResumeData(**safe)
                    logger.info(f"Partial salvage succeeded on attempt {attempt}")
                    return resume
                except Exception:
                    pass

        logger.warning(f"Attempt {attempt}: could not parse response as JSON")
        logger.warning(f"LLM said: {raw[:300]}")

        # Stricter retry prompt
        prompt = (
            "YOU MUST OUTPUT ONLY JSON. START WITH {{ END WITH }}.\n"
            "NO OTHER TEXT AT ALL. Previous attempt failed.\n\n"
            + build_prompt(clean_text)
        )

    # All LLM attempts failed — try regex fallback on original resume text
    logger.warning("All LLM attempts failed — trying regex fallback")
    fallback = regex_fallback(raw if 'raw' in dir() else "", clean_text)
    if fallback:
        logger.info(
            f"Regex fallback succeeded "
            f"(confidence={fallback.confidence_score()})"
        )
        return fallback

    logger.error("All extraction methods failed")
    return None