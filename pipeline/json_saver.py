# pipeline/json_saver.py

import os
import json
import logging
from pathlib import Path
from pipeline.validator import ResumeData

logger = logging.getLogger(__name__)


def _clean_output(data: dict) -> dict:
    """
    Remove empty/null-only entries from list fields.
    Prevents blank objects like {"degree": null, "institution": null}
    appearing in the final JSON.
    """
    list_fields = ["education", "experience", "projects", "certifications"]
    for field in list_fields:
        entries = data.get(field, [])
        cleaned = []
        for entry in entries:
            if isinstance(entry, dict):
                # Keep entry only if at least one value is non-null and non-empty
                has_value = any(
                    v is not None and str(v).strip() not in ("", "null", "none", "[]")
                    for v in entry.values()
                )
                if has_value:
                    cleaned.append(entry)
        data[field] = cleaned
    return data


def save_to_json(resume: ResumeData, pdf_path: str, output_folder: str) -> str | None:
    try:
        os.makedirs(output_folder, exist_ok=True)

        pdf_stem    = Path(pdf_path).stem
        output_path = os.path.join(output_folder, f"{pdf_stem}.json")

        data = resume.model_dump()
        data = _clean_output(data)

        data["_meta"] = {
            "source_file":      os.path.basename(pdf_path),
            "confidence_score": resume.confidence_score(),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved: {output_path}")
        return output_path

    except Exception as e:
        logger.error(f"Failed to save JSON for {pdf_path}: {e}")
        return None