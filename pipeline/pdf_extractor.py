# pipeline/pdf_extractor.py
# ============================================================
# Extracts text from PDF files.
#
# Problem this solves:
#   Many faculty CVs use two-column layouts. A naive
#   pdf.extract_text() reads left-column and right-column
#   text interleaved, producing garbage like:
#     "SKILLS SAMPURNA SENGUPTA Languages English TEACHING"
#
# Fix:
#   We extract individual words with their (x, y) coordinates,
#   group them into lines by y-position, then sort each line
#   left-to-right. This reconstructs the correct reading order
#   regardless of column layout.
# ============================================================

import logging
import pdfplumber

logger = logging.getLogger(__name__)


def extract_pdf_text(pdf_path: str) -> str:
    """
    Extract all text from a PDF file using position-aware extraction.

    Returns a clean string with one line per visual line in the PDF.
    Returns empty string if extraction fails.
    """
    try:
        pages_text = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):

                # extract_words() gives every word with x0, top coordinates
                words = page.extract_words(
                    x_tolerance=3,   # words within 3px horizontally = same word
                    y_tolerance=3,   # words within 3px vertically = same line
                )

                if not words:
                    # Fallback: use basic text extraction for this page
                    fallback = page.extract_text()
                    if fallback:
                        pages_text.append(fallback.strip())
                    logger.debug(f"Page {page_num}: no words found, used fallback")
                    continue

                # --- Group words into lines by y-position ---
                # We round 'top' to nearest 5px so words on the same
                # visual line (which may differ by 1-2px) get grouped together.
                lines: dict[int, list] = {}
                for word in words:
                    line_key = round(word["top"] / 5) * 5
                    lines.setdefault(line_key, []).append(word)

                # --- Reconstruct lines: top-to-bottom, left-to-right ---
                result_lines = []
                for key in sorted(lines.keys()):
                    line_words = sorted(lines[key], key=lambda w: w["x0"])
                    line_text  = " ".join(w["text"] for w in line_words)
                    result_lines.append(line_text)

                pages_text.append("\n".join(result_lines))

        full_text = "\n".join(pages_text)
        logger.info(
            f"Extracted {len(full_text)} chars from {pdf_path}"
        )
        return full_text

    except Exception as e:
        logger.error(f"PDF extraction failed for {pdf_path}: {e}")
        return ""