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

SYSTEM_PROMPT = """You are a resume parser that outputs ONLY raw JSON.
Never use markdown. Never add explanations. Never add extra fields.
Use EXACTLY the field names shown in the example. Nothing else."""


def build_prompt(resume_text: str) -> str:
    return f"""Parse the resume below and return a JSON object.

CRITICAL RULES:
1. Use EXACTLY these field names — no others, no variations
2. Output ONLY the JSON — no text before or after
3. Start with {{ and end with }}
4. If a field is not found use null for strings, [] for lists
5. "skills" must be a flat list of strings like ["Python", "Java"]
6. All values must be strings — convert numbers to strings

HERE IS THE EXACT FORMAT TO USE (copy this structure exactly):

{{
  "full_name": "John Doe",
  "email": "john@example.com",
  "phone": "9876543210",
  "linkedin_url": "linkedin.com/in/johndoe",
  "github_url": "github.com/johndoe",
  "location": "Mumbai, India",
  "summary": "Professor with 10 years experience in ML",
  "skills": ["Python", "Machine Learning", "TensorFlow"],
  "education": [
    {{
      "degree": "Ph.D. in Computer Science",
      "institution": "IIT Bombay",
      "field_of_study": "Computer Science",
      "graduation_year": "2020",
      "cgpa": "8.5"
    }}
  ],
  "experience": [
    {{
      "job_title": "Assistant Professor",
      "company_name": "IIT Delhi",
      "start_date": "Jan 2020",
      "end_date": "Present",
      "description": ["Taught ML courses", "Supervised PhD students"]
    }}
  ],
  "projects": [
    {{
      "project_name": "Resume Parser",
      "description": "Built an NLP pipeline",
      "technologies_used": "Python, spaCy"
    }}
  ],
  "certifications": [
    {{
      "certification_name": "AWS Certified",
      "issuing_organization": "Amazon",
      "issue_date": "2022"
    }}
  ]
}}

DO NOT use field names like "Name", "Contact", "Education" — use ONLY the exact names above.
DO NOT nest email/phone inside a "Contact" object — put them at the top level.
DO NOT add fields like "publications", "research_area", "awards" — they are not in the schema.

RESUME TO PARSE:
{resume_text}

JSON:"""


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

    # Strategy 4: fix common LLM JSON mistakes
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        # trailing commas
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        # single quotes
        candidate = re.sub(r":\s*'([^']*)'", r': "\1"', candidate)
        # Python-style values like 40(4) → "40(4)"
        candidate = re.sub(r':\s*(\d+\(\d+\))', r': "\1"', candidate)
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # Strategy 5: aggressive brace closing for truncated responses
    if start != -1:
        candidate = text[start:]
        opens      = candidate.count("{")
        closes     = candidate.count("}")
        arr_opens  = candidate.count("[")
        arr_closes = candidate.count("]")
        need_arr = max(0, arr_opens - arr_closes)
        need_obj = max(0, opens - closes)
        candidate = candidate + "]" * need_arr + "}" * need_obj
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                logger.debug("JSON recovered via brace-balancing")
                return data
        except json.JSONDecodeError:
            pass

    # Strategy 6: brute-force suffix combinations for deeply truncated JSON
    if start != -1:
        for suffix in ["}]}", "}]}]}", "}]}}",  "}}]}", "}]}]}}}","}}]}]}"]:
            try:
                candidate = text[start:] + suffix
                candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
                data = json.loads(candidate)
                if isinstance(data, dict):
                    logger.debug(f"JSON recovered via suffix: {suffix}")
                    return data
            except json.JSONDecodeError:
                pass

    # Strategy 7: field-by-field regex extraction from partial JSON text
    # Used when JSON is so truncated that brace-balancing cannot fix it
    if start != -1:
        partial = text[start:]
        extracted = {}
        # Extract simple string fields
        for field in ["full_name","email","phone","linkedin_url",
                      "github_url","location","summary"]:
            m = re.search(
                rf'"{field}"\s*:\s*"([^"]*)"', partial
            )
            if m:
                extracted[field] = m.group(1)
        # Extract skills array
        m = re.search(r'"skills"\s*:\s*\[([^\]]*)\]', partial)
        if m:
            skills_raw = m.group(1)
            extracted["skills"] = re.findall(r'"([^"]+)"', skills_raw)
        if extracted:
            logger.debug("JSON recovered via field-by-field regex (Strategy 7)")
            return extracted

    return None


# ============================================================
# FIELD NAME NORMALIZER
# Handles LLM using wrong field names like "Name" → "full_name"
# ============================================================

FIELD_ALIASES = {
    # top-level scalar fields
    "name":              "full_name",
    "full name":         "full_name",
    "candidate_name":    "full_name",
    "candidate name":    "full_name",
    "Email":             "email",
    "Phone":             "phone",
    "phone_number":      "phone",
    "mobile":            "phone",
    "Mobile":            "phone",
    "linkedin":          "linkedin_url",
    "LinkedIn":          "linkedin_url",
    "github":            "github_url",
    "GitHub":            "github_url",
    "Location":          "location",
    "address":           "location",
    "Address":           "location",
    "Summary":           "summary",
    "objective":         "summary",
    "Objective":         "summary",
    "profile":           "summary",
    "Profile":           "summary",
    # list fields
    "Skills":            "skills",
    "technical_skills":  "skills",
    "Technical Skills":  "skills",
    "skill_set":         "skills",
    "Education":         "education",
    "educational_background": "education",
    "Experience":        "experience",
    "work_experience":   "experience",
    "Work Experience":   "experience",
    "employment":        "experience",
    "Projects":          "projects",
    "Certifications":    "certifications",
    "certificates":      "certifications",
    "Certificates":      "certifications",
}

# Valid top-level fields in our schema
VALID_FIELDS = {
    "full_name", "email", "phone", "linkedin_url", "github_url",
    "location", "summary", "skills", "education", "experience",
    "projects", "certifications"
}

# Education sub-field aliases
EDU_ALIASES = {
    "Degree":      "degree",
    "Institution": "institution",
    "University":  "institution",
    "School":      "institution",
    "College":     "institution",
    "Field":       "field_of_study",
    "Major":       "field_of_study",
    "Year":        "graduation_year",
    "Duration":    "graduation_year",
    "Passing Year":"graduation_year",
    "CGPA":        "cgpa",
    "GPA":         "cgpa",
    "Percentage":  "cgpa",
    "Marks":       "cgpa",
}

# Experience sub-field aliases
EXP_ALIASES = {
    "Position":      "job_title",
    "Role":          "job_title",
    "Title":         "job_title",
    "Designation":   "job_title",
    "Company":       "company_name",
    "Organization":  "company_name",
    "Employer":      "company_name",
    "Institute":     "company_name",
    "Duration":      "start_date",
    "Period":        "start_date",
    "Description":   "description",
    "Responsibilities": "description",
}

# Project sub-field aliases
PROJ_ALIASES = {
    "Project":       "project_name",
    "Name":          "project_name",
    "Title":         "project_name",
    "Description":   "description",
    "Technologies":  "technologies_used",
    "Tech Stack":    "technologies_used",
    "Tools":         "technologies_used",
}

# Certification sub-field aliases
CERT_ALIASES = {
    "Certificate":   "certification_name",
    "Name":          "certification_name",
    "Title":         "certification_name",
    "Issuer":        "issuing_organization",
    "Organization":  "issuing_organization",
    "Provider":      "issuing_organization",
    "Date":          "issue_date",
    "Year":          "issue_date",
}


def normalize_subfields(items: list, aliases: dict) -> list:
    """Rename sub-field keys in a list of dicts using aliases."""
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        normalized = {}
        for k, v in item.items():
            new_key = aliases.get(k, k)
            normalized[new_key] = v
        result.append(normalized)
    return result


def normalize_fields(data: dict) -> dict:
    """
    Rename top-level keys using FIELD_ALIASES,
    then normalize sub-fields in nested sections,
    then drop any keys not in VALID_FIELDS.
    """
    # Step 1: rename top-level keys
    renamed = {}
    for k, v in data.items():
        new_key = FIELD_ALIASES.get(k, k)
        renamed[new_key] = v

    # Step 2: handle nested "Contact" object
    # LLM sometimes puts email/phone inside {"Contact": {"Email": ...}}
    contact = renamed.pop("Contact", renamed.pop("contact", None))
    if isinstance(contact, dict):
        for k, v in contact.items():
            norm_k = FIELD_ALIASES.get(k, k.lower())
            if norm_k in VALID_FIELDS and norm_k not in renamed:
                # Flatten list values like {"Email": ["a@b.com"]}
                if isinstance(v, list) and len(v) == 1:
                    v = v[0]
                renamed[norm_k] = v

    # Step 3: normalize sub-fields
    if "education" in renamed and isinstance(renamed["education"], list):
        renamed["education"] = normalize_subfields(
            renamed["education"], EDU_ALIASES
        )
    if "experience" in renamed and isinstance(renamed["experience"], list):
        renamed["experience"] = normalize_subfields(
            renamed["experience"], EXP_ALIASES
        )
        # Handle "Duration" split into start/end
        for exp in renamed["experience"]:
            if "start_date" in exp and isinstance(exp["start_date"], str):
                dur = exp["start_date"]
                if " - " in dur:
                    parts = dur.split(" - ", 1)
                    exp["start_date"] = parts[0].strip()
                    if "end_date" not in exp or not exp["end_date"]:
                        exp["end_date"] = parts[1].strip()

    if "projects" in renamed and isinstance(renamed["projects"], list):
        renamed["projects"] = normalize_subfields(
            renamed["projects"], PROJ_ALIASES
        )
    if "certifications" in renamed and isinstance(renamed["certifications"], list):
        renamed["certifications"] = normalize_subfields(
            renamed["certifications"], CERT_ALIASES
        )

    # Step 4: keep only valid fields
    clean = {k: v for k, v in renamed.items() if k in VALID_FIELDS}

    return clean


# ============================================================
# REGEX FALLBACK
# ============================================================

def regex_fallback(resume_text: str) -> ResumeData | None:
    logger.info("Attempting regex fallback")
    data: dict = {}

    email = re.search(r"[\w.\-+]+@[\w.\-]+\.\w{2,}", resume_text)
    if email:
        data["email"] = email.group(0)

    phone = re.search(
        r"(?:\+91[\s\-]?)?[6-9]\d{9}|\+?\d[\d\s\-().]{8,15}\d",
        resume_text
    )
    if phone:
        data["phone"] = phone.group(0).strip()

    for line in resume_text.split("\n")[:20]:
        line = line.strip()
        if not line or any(c.isdigit() for c in line):
            continue
        words = line.split()
        if 2 <= len(words) <= 5 and all(w[0].isupper() for w in words if w):
            skip = {"curriculum","vitae","resume","cv","page","dear","to","the"}
            if not any(w.lower() in skip for w in words):
                data["full_name"] = line
                break

    linkedin = re.search(r"linkedin\.com/in/[\w\-]+", resume_text, re.IGNORECASE)
    if linkedin:
        data["linkedin_url"] = linkedin.group(0)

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
            "num_predict": 4096,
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

    last_raw = ""
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        logger.info(f"LLM call attempt {attempt}/{LLM_MAX_RETRIES}")

        try:
            raw = call_ollama(prompt)
            last_raw = raw
        except requests.RequestException as e:
            logger.error(f"Ollama unreachable: {e}")
            return None

        if not raw:
            logger.warning(f"Attempt {attempt}: empty response")
            continue

        parsed = extract_json_from_response(raw)

        if parsed is not None:
            # Normalize field names before validating
            parsed = normalize_fields(parsed)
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
                    logger.info(f"Partial salvage on attempt {attempt}")
                    return resume
                except Exception:
                    pass

        logger.warning(f"Attempt {attempt}: could not parse as JSON")
        logger.warning(f"LLM said: {raw[:300]}")

        prompt = (
            "YOU MUST OUTPUT ONLY JSON. START WITH {{ END WITH }}.\n"
            "Use EXACTLY the field names from the example. No other fields.\n\n"
            + build_prompt(clean_text)
        )

    # Regex fallback
    logger.warning("All LLM attempts failed — trying regex fallback")
    fallback = regex_fallback(clean_text)
    if fallback:
        logger.info(f"Regex fallback succeeded (confidence={fallback.confidence_score()})")
        return fallback

    logger.error("All extraction methods failed")
    return None