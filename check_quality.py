# check_quality.py
# ============================================================
# Run this after the pipeline to get a quality report.
#
# Usage:
#   python check_quality.py
#
# Shows per-file scores and an overall summary table.
# ============================================================

import os
import json
from pathlib import Path
from config import OUTPUT_FOLDER

# Fields we care about and their weights
FIELD_CHECKS = {
    "full_name":    {"weight": 3, "type": "scalar"},
    "email":        {"weight": 3, "type": "scalar"},
    "phone":        {"weight": 2, "type": "scalar"},
    "location":     {"weight": 1, "type": "scalar"},
    "linkedin_url": {"weight": 1, "type": "scalar"},
    "summary":      {"weight": 1, "type": "scalar"},
    "skills":       {"weight": 2, "type": "list"},
    "education":    {"weight": 3, "type": "list"},
    "experience":   {"weight": 3, "type": "list"},
    "projects":     {"weight": 1, "type": "list"},
    "certifications":{"weight": 1, "type": "list"},
}

def grade(score):
    if score >= 90: return "A"
    if score >= 75: return "B"
    if score >= 60: return "C"
    if score >= 40: return "D"
    return "F"

def check_file(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    results = {}
    total_weight  = 0
    earned_weight = 0

    for field, cfg in FIELD_CHECKS.items():
        w   = cfg["weight"]
        val = data.get(field)
        total_weight += w

        if cfg["type"] == "scalar":
            filled = bool(val and str(val).strip())
        else:
            filled = bool(val and len(val) > 0)

        results[field] = filled
        if filled:
            earned_weight += w

    score = round(earned_weight / total_weight * 100, 1)
    return {
        "file":   os.path.basename(path),
        "score":  score,
        "grade":  grade(score),
        "fields": results,
        "confidence": data.get("_meta", {}).get("confidence_score", 0),
    }


def run_quality_check():
    json_files = sorted(
        p for p in Path(OUTPUT_FOLDER).glob("*.json")
        if p.name != "_summary.json"
    )

    if not json_files:
        print(f"No JSON files found in {OUTPUT_FOLDER}/")
        return

    print(f"\n{'═'*72}")
    print(f"  QUALITY REPORT  —  {len(json_files)} resumes")
    print(f"{'═'*72}")
    print(f"  {'File':<40} {'Score':>6}  {'Grade'}  {'Confidence'}")
    print(f"  {'─'*40} {'─'*6}  {'─'*5}  {'─'*10}")

    all_results = []
    grade_counts = {"A":0,"B":0,"C":0,"D":0,"F":0}
    missing_fields = {f: 0 for f in FIELD_CHECKS}

    for path in json_files:
        r = check_file(str(path))
        all_results.append(r)
        grade_counts[r["grade"]] += 1

        # Track which fields are missing across all files
        for field, filled in r["fields"].items():
            if not filled:
                missing_fields[field] += 1

        # Color-code by grade
        grade_symbol = {"A":"✓","B":"✓","C":"~","D":"✗","F":"✗"}.get(r["grade"],"?")
        print(
            f"  {grade_symbol} {r['file']:<38} "
            f"{r['score']:>6.1f}%  "
            f"  {r['grade']}    "
            f"{r['confidence']:.2f}"
        )

    # Summary stats
    avg_score = sum(r["score"] for r in all_results) / len(all_results)
    print(f"\n{'─'*72}")
    print(f"  Average score : {avg_score:.1f}%  ({grade(avg_score)})")
    print(f"  Grade distribution: " +
          "  ".join(f"{g}={c}" for g,c in grade_counts.items() if c > 0))

    # Most commonly missing fields
    print(f"\n  Most commonly missing fields:")
    for field, count in sorted(missing_fields.items(), key=lambda x: -x[1]):
        if count > 0:
            pct = round(count / len(all_results) * 100)
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
            print(f"    {field:<20} {bar} missing in {count}/{len(all_results)} files ({pct}%)")

    # Files needing attention
    bad = [r for r in all_results if r["grade"] in ("D","F")]
    if bad:
        print(f"\n  ⚠ Files needing attention (D/F grade):")
        for r in bad:
            missing = [f for f, ok in r["fields"].items() if not ok]
            print(f"    ✗ {r['file']}")
            print(f"      Missing: {', '.join(missing)}")

    print(f"{'═'*72}\n")


if __name__ == "__main__":
    run_quality_check()