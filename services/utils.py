"""
Utility helpers
---------------
Generic, domain-agnostic text utilities.  No database-specific names
(entity labels, property values, project names, etc.) are hardcoded here.
"""
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Stop words (common English words that are not proper nouns) ───────────────

STOP_WORDS = {
    "which", "who", "what", "does", "is", "from", "work", "on", "in",
    "tell", "me", "show", "give", "details", "about", "the", "a", "an",
    "of", "for", "please", "could", "you", "find", "search", "where",
    "all", "list", "members", "people", "staff",
    "department", "departments", "location", "locations", "project", "projects",
    "skill", "skills", "role", "roles", "manager", "name", "names", "city",
    "expert", "experts", "employee", "employees",
    "most", "least", "than", "more", "less", "top", "total", "average",
    "highest", "lowest", "how", "many", "get", "has", "have", "had",
    "do", "did", "are", "by", "at", "with", "about", "under",
    "share", "same", "common", "similar", "different", "not", "across",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
}


def extract_name(question: str) -> Optional[str]:
    """
    Extract a likely proper-noun entity name from a natural-language question.

    Strategy:
      1. Collect capitalised words that are not in STOP_WORDS.
      2. Return them joined as a name candidate.
      3. If no capitalised words found, fall back to the final non-stop-word tokens.

    This is intentionally generic — it does not know which names exist in the
    database.  The caller should pass the result to Neo4j via a
    CONTAINS / toLower filter so partial matches still work.
    """
    if not question:
        return None

    # Strip punctuation (keep apostrophes for names like "O'Brien")
    clean_q = re.sub(r"[^\w\s']", "", question)
    words = clean_q.split()

    if not words:
        return None

    # 1. Capitalised-word heuristic
    name_parts = [
        w for w in words
        if w[0].isupper() and w.lower() not in STOP_WORDS
    ]
    if name_parts:
        candidate = " ".join(name_parts)
        if candidate.lower() not in STOP_WORDS:
            logger.debug("extract_name(%r) -> capitalised heuristic: %r", question, candidate)
            return candidate

    # 2. Fallback: last 1-2 non-stop-word tokens (likely the entity name)
    fallback_parts = [w for w in words if w.lower() not in STOP_WORDS]
    if fallback_parts:
        candidate = " ".join(fallback_parts[-2:])
        logger.debug("extract_name(%r) -> fallback heuristic: %r", question, candidate)
        return candidate

    return None
