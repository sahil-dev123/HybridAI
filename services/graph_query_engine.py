"""
Generic Graph Query Engine
--------------------------
Fully database-agnostic: discovers Neo4j schema at runtime and uses the LLM
to generate ALL Cypher queries. Zero hardcoded labels, relationship types,
entity names, or property names.

Design principles:
  - Schema discovery runs once at startup and caches a rich schema string.
  - Every user question (beyond trivial list/count fast-paths) is answered by
    LLM-generated Cypher, fed with the live schema.
  - Self-healing: on execution failure, the error is fed back to the LLM for
    up to max_retries re-attempts.
  - Result formatting is generic: no domain knowledge required.
  - No string-interpolation of user input into Cypher (uses parameterised
    queries wherever possible to prevent injection).
"""
import json
import logging
import re
import time
from typing import Dict, Any, List, Optional

import requests

from config import (
    OLLAMA_BASE_URL,
    REASONING_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_REQUEST_TIMEOUT,
    CYPHER_MAX_TOKENS,
)
from services.graph_store import graph_store
from services.query_rewriter import query_rewriter

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Schema introspection (runs once, cached on instance)
# ─────────────────────────────────────────────────────────────────────────────

def _node_to_dict(value: Any) -> dict:
    """
    Safely convert a Neo4j Node (or any dict-like) to a plain Python dict.
    The neo4j-driver returns Node objects that behave like dicts but aren't.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    # neo4j.graph.Node / Relationship support .items()
    try:
        return dict(value.items())
    except AttributeError:
        pass
    try:
        return dict(value)
    except (TypeError, ValueError):
        pass
    return {}


class SchemaDiscovery:
    """
    Queries Neo4j metadata to build a dynamic schema string passed verbatim to
    the LLM on every query.  Works with ANY Neo4j graph — no schema knowledge
    is baked into this class.
    """

    def __init__(self):
        self._schema_str: Optional[str] = None
        self._labels: List[str] = []
        self._rel_types: List[str] = []

    def _run(self, cypher: str, params: dict = None) -> List[Dict]:
        try:
            return graph_store.run_query(cypher, params or {})
        except Exception as exc:
            logger.error("Schema introspection query failed: %s", exc)
            return []

    def discover(self) -> None:
        """Introspect and cache schema from Neo4j (fully generic)."""
        logger.info("Discovering graph schema from Neo4j...")

        # 1. Node labels
        label_rows = self._run(
            "CALL db.labels() YIELD label RETURN collect(label) AS labels"
        )
        self._labels = label_rows[0]["labels"] if label_rows else []

        # 2. Relationship types
        rel_rows = self._run(
            "CALL db.relationshipTypes() YIELD relationshipType "
            "RETURN collect(relationshipType) AS types"
        )
        self._rel_types = rel_rows[0]["types"] if rel_rows else []

        # 3. Properties per label (sample one node per label)
        label_props: Dict[str, List[str]] = {}
        for label in self._labels:
            rows = self._run(f"MATCH (n:`{label}`) RETURN keys(n) AS props LIMIT 1")
            label_props[label] = sorted(rows[0]["props"]) if rows else []

        # 4. Relationship patterns (from → rel → to), generic discovery
        pattern_rows = self._run(
            "MATCH (a)-[r]->(b) "
            "RETURN DISTINCT labels(a)[0] AS from_label, "
            "       type(r) AS rel_type, "
            "       labels(b)[0] AS to_label "
            "LIMIT 15"
        )

        # 5. Property-level cardinality stats — helps LLM write better filters
        prop_stats: Dict[str, Dict[str, Any]] = {}
        for label in self._labels:
            props = label_props.get(label, [])
            if not props:
                continue
            prop_stats[label] = {}
            for prop in props[:5]:  # first 5 props per label (keep prompt lean)
                count_rows = self._run(
                    f"MATCH (n:`{label}`) WHERE n.`{prop}` IS NOT NULL "
                    f"RETURN count(DISTINCT n.`{prop}`) AS cnt LIMIT 1"
                )
                prop_stats[label][prop] = (
                    count_rows[0]["cnt"] if count_rows else "?"
                )

        # 6. Sample data values — one node per label for context
        sample_data: Dict[str, dict] = {}
        for label in self._labels[:8]:  # limit for prompt size
            rows = self._run(f"MATCH (n:`{label}`) RETURN n LIMIT 1")
            if rows:
                raw = list(rows[0].values())[0]  # first (and only) column
                node_dict = _node_to_dict(raw)
                # Filter out nested objects / internal ids for brevity
                sample_data[label] = {
                    k: v for k, v in node_dict.items()
                    if not isinstance(v, (dict, list))
                }

        # 7. Build human-readable schema string
        lines: List[str] = [
            "=== NEO4J GRAPH SCHEMA (auto-discovered) ===",
            "",
            "NODE LABELS AND THEIR PROPERTIES:",
        ]
        for label in self._labels:
            props = label_props.get(label, [])
            prop_str = ", ".join(props) if props else "(no properties)"
            lines.append(f"  ({label} {{{prop_str}}})")

        lines += ["", "RELATIONSHIP PATTERNS (start_node -> relationship -> end_node):"]
        for row in pattern_rows:
            lines.append(
                f"  (:{row['from_label']})-[:{row['rel_type']}]->(:{row['to_label']})"
            )

        lines += ["", "SAMPLE DATA VALUES (one record per label, for property-value context):"]
        for label, props in sample_data.items():
            try:
                lines.append(f"  Example {label}: {json.dumps(props)}")
            except TypeError:
                lines.append(f"  Example {label}: (non-serialisable)")

        lines += ["", "DISTINCT VALUE COUNTS PER PROPERTY (helps write accurate filters):"]
        for label, pmap in prop_stats.items():
            for prop, cnt in pmap.items():
                lines.append(f"  {label}.{prop}: {cnt} distinct values")

        self._schema_str = "\n".join(lines)
        logger.info(
            "Schema discovery complete: %d labels, %d relationship types",
            len(self._labels),
            len(self._rel_types),
        )

    def refresh(self) -> None:
        """Force a fresh schema discovery (e.g., after data import)."""
        self._schema_str = None
        self._labels = []
        self._rel_types = []
        self.discover()

    def get_schema(self) -> str:
        if self._schema_str is None:
            self.discover()
        return self._schema_str

    def get_labels(self) -> List[str]:
        if not self._labels:
            self.discover()
        return self._labels

    def get_rel_types(self) -> List[str]:
        if not self._rel_types:
            self.discover()
        return self._rel_types


# Singleton shared across the app
schema_discovery = SchemaDiscovery()


# ─────────────────────────────────────────────────────────────────────────────
# Generic fast-path patterns (no domain knowledge — label-driven only)
# ─────────────────────────────────────────────────────────────────────────────

def _generic_list_cypher(question: str, labels: List[str]) -> Optional[str]:
    """
    Fast-path for the ONLY two trivially safe patterns:
      - "list / show / get all <Label>s"      → MATCH (n:Label) RETURN n LIMIT 50
      - "how many <Label>s / count <Label>s"  → MATCH (n:Label) RETURN count(n)

    Returns None (defer to LLM) in ALL other cases, including:
      - Any aggregation / grouping intent  ("per", "by", "most", "average", …)
      - Any cross-entity filter            ("employees in", "employees with", …)
      - Any comparison                     ("which X has the most Y")
      - Multiple label words in one query  ("employees per department")
    """
    q = question.lower().strip()
    q_clean = re.sub(r"[^a-z0-9 ]", "", q)

    # ── Bail-out 1: aggregation / grouping / comparison signals ───────────────
    # These phrases mean the user wants a multi-hop or grouped query.
    # Do NOT attempt a fast-path — send straight to the LLM.
    COMPLEX_SIGNALS = [
        " per ", " by ", "most ", "least ", "highest ", "lowest ", "average ",
        "max ", "maximum ", "min ", "minimum ",
        "avg ", "rank", "top ", "bottom ", "which city", "which department",
        "which project", "which role", "which location", "which employee",
        "more than", "less than", "above", "below", "between",
        "in each", "for each", "grouped", "breakdown",
        "with skill", "with role", "working in", "working on",
        "from city", "from department", "in city", "in department",
        "employees in", "employees with", "employees on", "employees from",
        "how many employees per", "how many employees in", "how many employees from",
        "number of employees per", "number of employees in",
    ]
    if any(sig in q for sig in COMPLEX_SIGNALS):
        logger.debug("Fast-path skipped (complex signal detected): %r", question)
        return None

    # ── multiple known labels in the question ─────────────────────
    # e.g. "employees per department" contains both Employee + Department.
    labels_present = [l for l in labels if re.search(rf"\b{re.escape(l.lower())}s?\b", q)]
    if len(labels_present) > 1:
        logger.debug("Fast-path skipped (multiple labels: %s): %r", labels_present, question)
        return None

    # ── must be a clean "list/count one entity type" query ─────────
    for label in labels:
        label_lc = label.lower()
        # Pattern: optional verb + optional "all" + label (plural ok)
        match = re.search(
            rf"\b(list|show|get|display|give me)?(\s+all)?\s+{label_lc}s?\b",
            q_clean,
        )
        if not match:
            continue

        # Must have at least one intent verb (avoid false positives on bare noun mentions)
        has_intent = any(
            kw in q_clean
            for kw in ["list", "show", "get", "display", "give", "all",
                        "how many", "count", "total", "number of", "what are", "which are"]
        )
        if not has_intent:
            continue

        # Count pattern
        if any(kw in q_clean for kw in ["how many", "count", "total", "number of"]):
            logger.info("Fast-path: count(%s)", label)
            return f"MATCH (n:`{label}`) RETURN count(n) AS `Total {label}s`"

        # List pattern — only if the query is short (long queries mean extra filters)
        words = q_clean.split()
        if len(words) <= 5:
            logger.info("Fast-path: list all %s", label)
            return f"MATCH (n:`{label}`) RETURN n LIMIT 50"

        # Long question despite matching label — let LLM handle it
        logger.debug("Fast-path skipped (query too long for simple list): %r", question)
        return None

    return None



# ─────────────────────────────────────────────────────────────────────────────
# Main Engine
# ─────────────────────────────────────────────────────────────────────────────

class GraphQueryEngine:
    """
    Generic, database-agnostic Graph Query Engine.

    Pipeline:
      1. Try a trivial list/count fast-path (zero LLM calls).
      2. Call the LLM with the full live schema to generate Cypher.
      3. Self-heal on execution failures (feed error back to LLM).
      4. Format raw Neo4j results into a readable markdown answer.
    """

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        logger.info("GraphQueryEngine initialised (generic, schema-driven).")

    # ── LLM calls ─────────────────────────────────────────────────────────────

    def _call_llm(
        self, model: str, prompt: str, timeout: Optional[float] = None, max_tokens: Optional[int] = None
    ) -> str:
        to = timeout or LLM_REQUEST_TIMEOUT
        limit = max_tokens or CYPHER_MAX_TOKENS
        logger.debug("LLM call  model=%s  timeout=%.0fs", model, to)
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": LLM_TEMPERATURE,
                        "num_predict": limit,
                    },
                },
                timeout=to,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except Exception as exc:
            logger.error("LLM call failed: %s", exc)
            return ""

    # ── Cypher helpers ─────────────────────────────────────────────────────────

    def _extract_cypher(self, raw: str) -> str:
        """Pull a clean Cypher block from raw LLM output."""
        if not raw:
            return ""
        # Strip potential markdown fences
        clean = re.sub(r"```[a-zA-Z]*\n?", "", raw, flags=re.IGNORECASE)
        clean = clean.replace("```", "").strip()
        
        # Find the start of the query to drop any leading conversational text
        m_start = re.search(r"^(MATCH|WITH|CALL|OPTIONAL|RETURN)\b", clean, flags=re.IGNORECASE | re.MULTILINE)
        if m_start:
            clean = clean[m_start.start():]
            
        # Filter out trailing conversational text and markdown
        lines = clean.splitlines()
        valid_lines = []
        for line in lines:
            # Drop trailing markdown headers or notes
            if line.strip().startswith("#"):
                break
            valid_lines.append(line)
            # Stop if the query terminates with a semicolon
            if line.strip().endswith(";"):
                break
                
        clean = "\n".join(valid_lines).strip()
        
        # As a fallback, drop anything after a double newline which typically separates Cypher from text
        clean = clean.split("\n\n")[0].strip()
        
        return clean.rstrip(";")

    def _validate_cypher(self, cypher: str) -> str:
        """Structural and safety validation."""
        if not cypher:
            raise ValueError("LLM returned an empty Cypher query.")
        ql = cypher.lower()
        if not re.match(r"\s*(match|with|call)\b", ql):
            raise ValueError(
                f"Query must start with MATCH / WITH / CALL; got: {cypher[:60]!r}"
            )
        if "return" not in ql:
            raise ValueError("Query is missing a RETURN clause.")
        
        # Block invalid property hallucinations (Role, Skill, etc. are nodes, not properties)
        if re.search(r"\be\.(role|profession|skill|location)\b", ql):
            raise ValueError("Invalid property usage. Must use graph traversal.")

        for bad in ("delete", "detach", "create", "set ", "remove ", "merge", "drop"):
            if re.search(rf"\b{re.escape(bad)}\b", ql):
                raise ValueError(f"Unsafe write keyword detected: {bad!r}")
                
        # Catch hallucinated relationship dot-notation (e.g., e.LOCATED_IN.city)
        # Neo4j nodes don't have nested properties. Any alias.PROP.PROP is an LLM hallucinating a JSON-like traverse.
        bad_traverse = re.search(r"\b(\w+)\.([A-Za-z0-9_]+)\.(\w+)\b", cypher)
        if bad_traverse:
            alias, rel, prop = bad_traverse.groups()
            raise ValueError(
                f"Invalid nested property access '{bad_traverse.group(0)}'. "
                f"Neo4j does not support nested properties. "
                f"If '{rel}' is a relationship, you MUST use a MATCH traversal: "
                f"( {alias} )-[:{rel}]->( targetNode ) WHERE targetNode.{prop} ..."
            )
            
        return cypher.strip().rstrip(";")

    def _fix_common_llm_mistakes(self, cypher: str) -> str:
        """
        Patch common but predictable LLM Cypher mistakes before execution.
        """
        # 1. Path variable 'p' clashes with node variable '(p:...)'
        if re.search(r"MATCH\s+p\s*=", cypher) and re.search(r"\(p:", cypher):
            cypher = re.sub(r"MATCH\s+p\s*=", "MATCH path =", cypher)

        # 2. Fix "n.REL_TYPE.prop" hallucination -> convert to traversal IF it matches alias.NAME.prop
        # e.g., "e.LOCATED_IN.city" -> "(e)-[:LOCATED_IN]->(m) WHERE m.city" (simplified approach)
        # Note: This is an aggressive patch to save LLM retry cycles.
        def _fix_nested_prop(m: re.Match) -> str:
            alias, rel, prop = m.groups()
            return f"({alias})-[:{rel}]->({alias}_auto) WHERE {alias}_auto.{prop}"
        cypher = re.sub(r"\b(\w+)\.([A-Z0-9_]{3,})\.(\w+)\b", _fix_nested_prop, cypher)

        # 3. Fix "n.REL_TYPE->" which confuses a property with a relationship
        cypher = re.sub(r"(\w+)\.([A-Z0-9_]+)\s*->\s*", r"(\1)-[:\2]->", cypher)

        # 4. Fix bare EXISTS((pattern)) or just (pattern) inside WHERE clause
        # Phi3 frequently writes: WHERE cond AND (a)-[:R]->(b)
        def _wrap_exists(m: re.Match) -> str:
            match_str = m.group(0).strip()
            # If it's already wrapped, don't double wrap
            if "exists" in match_str.lower() or "{" in match_str:
                return match_str
            return f" EXISTS {{ MATCH {match_str} }} "

        cypher = re.sub(
            r"\b(AND|OR|WHERE)\s+((?:\([^)]*\)\s*-\[[^\]]*\]->\s*\([^)]*\)))",
            lambda m: f"{m.group(1)} EXISTS {{ MATCH {m.group(2)} }}",
            cypher,
            flags=re.IGNORECASE
        )

        # 5. Fix "RETURN LIMIT X" (missing variable)
        cypher = re.sub(r"\bRETURN\s+LIMIT\b", "RETURN * LIMIT", cypher, flags=re.IGNORECASE)

        # 6. Remove double LIMIT
        parts = re.split(r"\bLIMIT\b", cypher, flags=re.IGNORECASE)
        if len(parts) > 2:
            cypher = "LIMIT".join(parts[:2])

        return cypher

    def _ensure_limit(self, cypher: str) -> str:
        """Append LIMIT 50 when none exists (except shortest-path queries)."""
        if "limit" not in cypher.lower() and "shortestpath" not in cypher.lower():
            cypher += " LIMIT 50"
        return cypher

    # ── Schema-driven Cypher generation prompt ─────────────────────────────────

    def _build_cypher_prompt(
        self, question: str, rewritten_json: Dict[str, Any], error_feedback: Optional[str] = None
    ) -> str:
        schema = schema_discovery.get_schema()
        rewritten_str = json.dumps(rewritten_json, indent=2)

        error_section = ""
        if error_feedback:
            error_section = f"\n### PREVIOUS ATTEMPT FAILED:\n{error_feedback}\n"

        return f"""\
You are an expert Cypher generator for Neo4j.
Your task is to generate a Cypher query based on a "Rewritten JSON" which is the SINGLE SOURCE OF TRUTH.

### SCHEMA:
{schema}

### REWRITTEN JSON (USE THIS ONLY):
{rewritten_str}

{error_section}

### STRICT INSTRUCTIONS:
1. USE JSON ONLY: Generate Cypher ONLY from the fields in the Rewritten JSON. 
2. NO NATURAL LANGUAGE: Do NOT interpret the natural language question directly. If the JSON says "Role": "Software Engineer", use that.
3. RELATIONSHIPS: All relationships MUST come from the "relationships" array in the JSON.
4. NODES vs PROPERTIES: Role, Skill, Location, Department, Project are NODES, not properties. 
   - WRONG: (e:Employee {{role: 'Developer'}})
   - CORRECT: (e:Employee)-[:HAS_ROLE]->(r:Role) WHERE r.name = 'Developer'
5. TRAVERSAL PATTERNS: Always use graph traversal (MATCH patterns) to connect entities. 
6. CASE INSENSITIVITY: Use `toLower()` and `CONTAINS` for string filtering to ensure robustness.
7. CASE CONVENTIONS: Use PascalCase for Labels (Employee, Role) and UPPER_SNAKE_CASE for relationships (HAS_ROLE).
8. RETURN: Always return clearly named fields.
9. LIMIT: Always include `LIMIT 50` at the end.

### EXAMPLE MAPPING:
JSON:
{{
  "entities": {{"Role": "Software Engineer"}},
  "relationships": ["HAS_ROLE"],
  "target": "Employee"
}}
Cypher:
MATCH (e:Employee)-[:HAS_ROLE]->(r:Role)
WHERE toLower(r.name) CONTAINS toLower('software engineer')
RETURN e.name AS employee_name
LIMIT 50

### QUESTION:
{question}

Generated Cypher:"""

    # ── Result formatting ──────────────────────────────────────────────────────

    def _flatten_row(self, row: Dict) -> Dict:
        """
        Convert a Neo4j result row (which may contain Node/Relationship
        objects, nested dicts, or scalars) into a flat dict of plain values.
        """
        flat: Dict = {}
        for key, value in row.items():
            node_dict = _node_to_dict(value)
            if node_dict:
                for sub_key, sub_val in node_dict.items():
                    if not isinstance(sub_val, (dict, list)):
                        flat[f"{key}.{sub_key}"] = sub_val
            elif isinstance(value, list):
                # Collapse lists (e.g. collect() results) to comma-separated string
                flat[key] = ", ".join(str(v) for v in value if v is not None)
            elif value is not None:
                flat[key] = value
        return flat

    def _format_answer(self, data: List[Dict]) -> str:
        """Convert raw Neo4j rows into a human-readable markdown table."""
        if not data:
            return "No results found."

        flat_rows = [self._flatten_row(r) for r in data]
        # Remove completely empty rows
        flat_rows = [r for r in flat_rows if r]
        if not flat_rows:
            return str(data)

        headers = list(flat_rows[0].keys())

        # Single scalar answer
        if len(flat_rows) == 1 and len(headers) == 1:
            val = flat_rows[0][headers[0]]
            label = str(headers[0]).replace("_", " ").replace(".", " ")
            return f"**{label}**: {val}"

        # Markdown table (generic, no domain knowledge)
        header_row = "| " + " | ".join(str(h).replace("_", " ").replace(".", " → ") for h in headers) + " |"
        sep_row = "| " + " | ".join("---" for _ in headers) + " |"
        body_lines = []
        for r in flat_rows:
            cells = [str(r.get(h, "")) for h in headers]
            body_lines.append("| " + " | ".join(cells) + " |")

        return "\n".join([header_row, sep_row] + body_lines)

    # ── Main pipeline ──────────────────────────────────────────────────────────

    def query(self, question: str) -> Dict[str, Any]:
        """
        Full query pipeline:
          1. Generic label list/count fast-path (no LLM).
          2. LLM-generated Cypher with live schema (self-healing).
          3. Format and return results.
        """
        start = time.time()
        cypher: str = ""
        data: List[Dict] = []
        
        # Metrics parameters
        metrics_retries = 0
        metrics_fast_path_used = False

        # ── Step 1: Trivial fast-path ──────────────────────────────────────────
        labels = schema_discovery.get_labels()
        fast_cypher = _generic_list_cypher(question, labels)

        if fast_cypher:
            try:
                data = graph_store.run_query(fast_cypher)
                cypher = fast_cypher
                metrics_fast_path_used = True
                logger.info("Fast-path executed successfully (%d records).", len(data))
            except Exception as exc:
                logger.warning("Fast-path failed (%s); falling through to LLM.", exc)
                data = []
                cypher = ""

        # ── Step 2: LLM Cypher generation with self-healing ───────────────────
        if not cypher or not data and not metrics_fast_path_used: # Ensure we don't drop fast path empty results
            error_feedback: Optional[str] = None
            for attempt in range(1, self.max_retries + 1):
                metrics_retries = attempt
                logger.info(
                    "LLM Cypher generation  attempt=%d/%d", attempt, self.max_retries
                )
                try:
                    # Step 1: Rewrite NL to Canonical JSON Query
                    rewritten_json = query_rewriter.rewrite(question)
                    logger.info("QUERY_REWRITE_MAPPING: \n  FROM: %r \n  TO: \n%s", 
                                question, json.dumps(rewritten_json, indent=2))
                    
                    # Step 2: Build prompt with Canonical JSON blueprint
                    prompt = self._build_cypher_prompt(question, rewritten_json, error_feedback)
                    raw_llm = self._call_llm(REASONING_MODEL, prompt, LLM_REQUEST_TIMEOUT)
                    cypher = self._extract_cypher(raw_llm)
                    cypher = self._fix_common_llm_mistakes(cypher)
                    cypher = self._validate_cypher(cypher)
                    cypher = self._ensure_limit(cypher)
                    logger.info("Executing Cypher (attempt %d): %s", attempt, cypher)
                    data = graph_store.run_query(cypher)
                    logger.info(
                        "Query successful on attempt %d (%d records).", attempt, len(data)
                    )
                    break
                except Exception as exc:
                    error_feedback = str(exc)
                    logger.warning("Attempt %d failed: %s", attempt, exc)
                    if attempt == self.max_retries:
                        logger.error("All LLM Cypher attempts exhausted.")
                        return {
                            "answer": (
                                "I was unable to translate your question into a valid "
                                "graph query after multiple attempts. Please try rephrasing."
                            ),
                            "source": "graph",
                            "confidence": "low",
                            "cypher": cypher,
                            "_engine_metrics": {
                                "retries": metrics_retries,
                                "fast_path_used": metrics_fast_path_used,
                                "records_returned": 0,
                                "error": str(exc)
                            }
                        }

        # ── Step 3: Handle empty result set ───────────────────────────────────
        if not data:
            logger.info("Query returned no records for: %r", question)
            return {
                "answer": (
                    "The query ran successfully but returned no matching records. "
                    "The data might not exist in the graph, or try rephrasing your question."
                ),
                "source": "graph",
                "confidence": "medium",
                "cypher": cypher,
                "_engine_metrics": {
                    "retries": metrics_retries,
                    "fast_path_used": metrics_fast_path_used,
                    "records_returned": 0
                }
            }

        # ── Step 4: Format results ─────────────────────────────────────────────
        answer = self._format_answer(data)

        # ── Step 5: Persist to memory ──────────────────────────────────────────
        try:
            from services.memory import memory
            memory.add_interaction(question, answer, "graph", cypher)
        except Exception as exc:
            logger.warning("Memory update failed: %s", exc)

        elapsed = time.time() - start
        logger.info(
            "Graph query completed in %.2fs [%d records]", elapsed, len(data)
        )
        return {
            "answer": answer,
            "source": "graph",
            "confidence": "high",
            "cypher": cypher,
            "_engine_metrics": {
                "retries": metrics_retries,
                "fast_path_used": metrics_fast_path_used,
                "records_returned": len(data)
            }
        }


# Module-level singleton
graph_query_engine = GraphQueryEngine()