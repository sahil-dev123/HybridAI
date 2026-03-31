"""
Document Processor — Parse and chunk uploaded documents using `unstructured`.
"""
import os
import shutil
import logging
from typing import List, Dict, Any, Optional

from unstructured.partition.auto import partition

from config import CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def _is_tesseract_available() -> bool:
    """Check if tesseract-ocr is installed on the system."""
    return shutil.which("tesseract") is not None



def parse_document(file_path: str, original_filename: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Parse a document and return a list of text chunks with metadata.
    Automatically detects if OCR (Tesseract) is available to process images.
    """
    file_name = original_filename or os.path.basename(file_path)
    logger.info("Initializing document parser for: '%s'", file_name)
    logger.info("File path: %s", file_path)

    try:
        # Always default to 'auto' for speed. It will instantly extract text using pdfminer,
        # and automatically fallback to OCR ONLY if a page is entirely an image (scanned).
        strategy = "auto"
        if _is_tesseract_available():
            logger.info("Tesseract OCR detected. 'auto' strategy will use it for scanned pages.")
        else:
            logger.info("Tesseract OCR NOT detected. Scanned pages will be ignored.")

        logger.info("Invoking 'unstructured' partition on file [strategy=%s]...", strategy)
        elements = partition(filename=file_path, strategy=strategy)
        logger.debug("Successfully partitioned file into %d elements.", len(elements))
    except Exception as e:
        logger.error("Partitioning FAILED for %s: %s", file_name, e)
        return []

    if not elements:
        logger.warning("No elements (text, tables, etc.) extracted from %s.", file_name)
        return []

    raw_segments: List[Dict[str, Any]] = []
    logger.debug("Summarizing extracted elements...")
    for i, el in enumerate(elements):
        text = str(el).strip()
        if not text:
            # logger.debug("Skipping empty element at index %d.", i)
            continue

        meta = el.metadata if hasattr(el, "metadata") else None
        page = None
        if meta and hasattr(meta, "page_number"):
            page = meta.page_number

        raw_segments.append({
            "text": text,
            "page": page,
            "element_type": type(el).__name__,
        })

    logger.info("Extracted %d valid text segments from %s.", len(raw_segments), file_name)

    logger.info("Starting recursive chunking process (CHUNK_SIZE=%d, OVERLAP=%d)...", CHUNK_SIZE, CHUNK_OVERLAP)
    chunks = _chunk_segments(raw_segments, file_name)
    logger.info("✔ Produced %d overlapping chunks from %s.", len(chunks), file_name)
    return chunks


def _chunk_segments(
    segments: List[Dict[str, Any]], source_name: str
) -> List[Dict[str, Any]]:
    """
    Merge small segments and split large ones into chunks.
    """
    if not segments:
        return []

    logger.debug("Running chunking algorithm on %d segments.", len(segments))
    chunks: List[Dict[str, Any]] = []
    current_text = ""
    current_page = segments[0]["page"] if segments else None
    current_order = 1

    for idx, seg in enumerate(segments):
        candidate = (current_text + "\n\n" + seg["text"]).strip() if current_text else seg["text"]

        if len(candidate) <= CHUNK_SIZE:
            current_text = candidate
            current_page = seg["page"] or current_page
        else:
            # Flush current buffer
            if current_text:
                logger.debug("Flushing chunk of size %d.", len(current_text))
                chunks.append(_make_chunk(current_text, source_name, current_page, current_order))
                current_order += 1

            # If this single segment exceeds chunk size, split it
            if len(seg["text"]) > CHUNK_SIZE:
                logger.debug("Segment at index %d is too large (%d chars); splitting manually.", idx, len(seg["text"]))
                sub_chunks, current_order = _split_long_text(seg["text"], source_name, seg["page"], current_order)
                logger.debug("Split segment into %d sub-chunks.", len(sub_chunks))
                chunks.extend(sub_chunks)
                current_text = ""
                current_page = seg["page"]
            else:
                current_text = seg["text"]
                current_page = seg["page"]

    # Flush remaining
    if current_text.strip():
        logger.debug("Flushing final chunk of size %d.", len(current_text))
        chunks.append(_make_chunk(current_text, source_name, current_page, current_order))
        current_order += 1

    return chunks


def _split_long_text(
    text: str,
    source_name: str,
    page: Optional[int],
    start_chunk_order: int
) -> tuple[List[Dict[str, Any]], int]:
    """Split a long text block into overlapping chunks."""
    chunks: List[Dict[str, Any]] = []
    start = 0
    current_order = start_chunk_order
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk_text = text[start:end]
        chunks.append(_make_chunk(chunk_text.strip(), source_name, page, current_order))
        current_order += 1
        start = end - CHUNK_OVERLAP
        # logger.debug("Sliding window to index %d.", start)
    return chunks, current_order


def _make_chunk(text: str, source: str, page: Optional[int], chunk_order: int) -> Dict[str, Any]:
    """Create a standardised chunk dict."""
    return {
        "text": text,
        "metadata": {
            "source": source,
            "page": page,
            "chunk_order": chunk_order,
        },
    }
