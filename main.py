# main.py
# ============================================================
# Entry point — runs the full pipeline on all PDFs in the
# resumes/ folder and saves extracted JSON to output/.
#
# Usage:
#   python main.py                  ← process all resumes
#   python main.py --file "CV.pdf"  ← process one file only
#   python main.py --dry-run        ← extract text only, no LLM
# ============================================================

import os
import sys
import json
import logging
import argparse
from pathlib import Path

from config import (
    LOG_LEVEL,
    RESUME_FOLDER,
    OUTPUT_FOLDER,
    LOG_FILE,
    MAX_CHARS_TO_LLM,
    MIN_TEXT_LENGTH,
)
from pipeline.pdf_extractor import extract_pdf_text
from pipeline.text_cleaner  import prepare_text_for_llm
from pipeline.llm_extractor import extract_resume_data
from pipeline.json_saver    import save_to_json


# ============================================================
# LOGGING SETUP
# ============================================================

def setup_logging():
    os.makedirs(os.path.dirname(LOG_FILE) if os.path.dirname(LOG_FILE) else ".", exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


# ============================================================
# PROCESS A SINGLE PDF
# ============================================================

def process_one(pdf_path: str, dry_run: bool = False) -> dict:
    """
    Run the full pipeline on a single PDF file.

    Returns a status dict:
        { "file": str, "status": "success"|"failed"|"skipped", "reason": str }
    """
    filename = os.path.basename(pdf_path)
    logger    = logging.getLogger(__name__)

    logger.info(f"{'─'*55}")
    logger.info(f"Processing: {filename}")

    # Step 1: Extract raw text from PDF
    raw_text = extract_pdf_text(pdf_path)

    if len(raw_text.strip()) < MIN_TEXT_LENGTH:
        logger.warning(
            f"SKIPPED {filename}: extracted text too short "
            f"({len(raw_text)} chars) — may be a scanned/image PDF"
        )
        return {"file": filename, "status": "skipped",
                "reason": "extracted text too short"}

    logger.info(f"Raw text: {len(raw_text)} chars")

    # Step 2: Clean and truncate for LLM
    clean_text = prepare_text_for_llm(raw_text, MAX_CHARS_TO_LLM)
    logger.info(f"Clean text: {len(clean_text)} chars (sent to LLM)")

    if dry_run:
        # Save cleaned text to output for inspection
        out_path = os.path.join(OUTPUT_FOLDER, Path(pdf_path).stem + "_text.txt")
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(clean_text)
        logger.info(f"DRY RUN: saved cleaned text to {out_path}")
        return {"file": filename, "status": "dry_run", "reason": "dry run mode"}

    # Step 3: Send to LLM for extraction
    resume = extract_resume_data(clean_text)

    if resume is None:
        logger.error(f"FAILED {filename}: LLM extraction returned nothing")
        return {"file": filename, "status": "failed",
                "reason": "LLM extraction failed"}

    # Step 4: Save to JSON
    saved_path = save_to_json(resume, pdf_path, OUTPUT_FOLDER)

    if saved_path is None:
        return {"file": filename, "status": "failed",
                "reason": "JSON save failed"}

    logger.info(
        f"SUCCESS {filename} "
        f"| confidence={resume.confidence_score()} "
        f"| skills={len(resume.skills)} "
        f"| edu={len(resume.education)} "
        f"| exp={len(resume.experience)}"
    )
    return {"file": filename, "status": "success", "reason": saved_path}


# ============================================================
# PROCESS ALL PDFs IN FOLDER
# ============================================================

def process_all(dry_run: bool = False):
    logger = logging.getLogger(__name__)

    pdf_files = sorted(Path(RESUME_FOLDER).glob("*.pdf"))

    if not pdf_files:
        logger.error(
            f"No PDF files found in '{RESUME_FOLDER}/' folder. "
            "Make sure your resumes are placed there."
        )
        return

    logger.info(f"Found {len(pdf_files)} PDF files in '{RESUME_FOLDER}/'")
    logger.info(f"Output will be saved to '{OUTPUT_FOLDER}/'")
    logger.info("="*55)

    results   = []
    succeeded = 0
    failed    = 0
    skipped   = 0

    for pdf_path in pdf_files:
        result = process_one(str(pdf_path), dry_run=dry_run)
        results.append(result)

        if result["status"] == "success":
            succeeded += 1
        elif result["status"] == "skipped":
            skipped += 1
        else:
            failed += 1

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------
    logger.info("="*55)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"  Total   : {len(pdf_files)}")
    logger.info(f"  Success : {succeeded}")
    logger.info(f"  Failed  : {failed}")
    logger.info(f"  Skipped : {skipped}")
    logger.info("="*55)

    if failed > 0:
        logger.info("Failed files:")
        for r in results:
            if r["status"] == "failed":
                logger.info(f"  ✗ {r['file']} — {r['reason']}")

    # Save a summary JSON
    summary_path = os.path.join(OUTPUT_FOLDER, "_summary.json")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "total":     len(pdf_files),
            "succeeded": succeeded,
            "failed":    failed,
            "skipped":   skipped,
            "files":     results,
        }, f, indent=2)
    logger.info(f"Summary saved: {summary_path}")


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    setup_logging()

    parser = argparse.ArgumentParser(
        description="Resume extraction pipeline"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Process a single PDF file (e.g. --file 'resumes/CV.pdf')"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract and clean text only — do NOT call the LLM"
    )
    args = parser.parse_args()

    if args.file:
        result = process_one(args.file, dry_run=args.dry_run)
        print(f"\nResult: {result}")
    else:
        process_all(dry_run=args.dry_run)