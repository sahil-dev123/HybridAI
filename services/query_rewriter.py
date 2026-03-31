import json
import logging
import requests
import re
from typing import Dict, Any, List, Optional

from config import (
    OLLAMA_BASE_URL,
    REASONING_MODEL,
    LLM_TEMPERATURE,
    LLM_REQUEST_TIMEOUT,
)

logger = logging.getLogger(__name__)

ALLOWED_RELATIONSHIPS = [
    "WORKS_IN", "WORKS_ON", "LOCATED_IN", "HAS_SKILL", "REPORTS_TO", "HAS_ROLE", "COLLABORATES_WITH", "MANAGES"
]

FALLBACK_JSON = {
    "intent": "fallback",
    "entities": {},
    "filters": {},
    "relationships": [],
    "target": "Employee",
    "output": ["name"],
    "aggregation": "none"
}

def _call_llm(question: str) -> Optional[str]:
    prompt = f"""You are building a PRODUCTION-GRADE Query Rewriter for a Neo4j Graph QA system.

Your job is to convert a user question into a STRUCTURED JSON representation that will be used to generate Cypher queries.

You MUST strictly follow the provided graph schema.

GRAPH SCHEMA (STRICT):

NODES:
* Employee
* Department
* Location
* Project
* Role
* Skill

RELATIONSHIPS:
* (Employee)-[:WORKS_IN]->(Department)
* (Employee)-[:WORKS_ON]->(Project)
* (Employee)-[:LOCATED_IN]->(Location)
* (Employee)-[:HAS_SKILL]->(Skill)
* (Employee)-[:REPORTS_TO]->(Employee)
* (Employee)-[:HAS_ROLE]->(Role)
* (Employee)-[:COLLABORATES_WITH]->(Employee)
* (Employee)-[:MANAGES]->(Employee)

PROPERTIES:
* name, id
* city, country
* budget
* salary
* level

TASK:
Convert the USER QUESTION into STRICT JSON.

DO NOT generate Cypher.
DO NOT explain anything.
DO NOT output text outside JSON.

OUTPUT FORMAT:
{{
"intent": "",
"entities": {{}},
"filters": {{}},
"relationships": [],
"target": "",
"output": [],
"aggregation": "none"
}}

RULES (CRITICAL):
1. ONLY use relationships listed above.
2. NEVER invent relationship names.
3. NEVER use nested properties (e.location.city ❌).
4. ALWAYS map queries to graph traversal.
5. Normalize entity names (e.g., "Naresh" → "Naresh Agarwal", "java" → "Java").
6. Infer relationships correctly:
   - department → WORKS_IN
   - project → WORKS_ON
   - location → LOCATED_IN
   - skill → HAS_SKILL
   - manager → REPORTS_TO or MANAGES
7. If query asks:
   - "where" → target = Location
   - "which project" → target = Project
   - "which department" → target = Department
8. Use aggregation = "distinct" if duplicates expected.

EXAMPLES:
Q: Naresh is in which department?
{{
"intent": "get_employee_department",
"entities": {{ "Employee": "Naresh Agarwal" }},
"filters": {{}},
"relationships": ["WORKS_IN"],
"target": "Department",
"output": ["name"],
"aggregation": "none"
}}

Q: Who reports to Naresh?
{{
"intent": "get_reportees",
"entities": {{ "Employee": "Naresh Agarwal" }},
"filters": {{}},
"relationships": ["REPORTS_TO"],
"target": "Employee",
"output": ["name"],
"aggregation": "none"
}}

Q: Employees with skill Java working from Gurugram
{{
"intent": "get_employees_by_skill_location",
"entities": {{ "Skill": "Java", "Location": "Gurugram" }},
"filters": {{}},
"relationships": ["HAS_SKILL", "LOCATED_IN"],
"target": "Employee",
"output": ["name"],
"aggregation": "none"
}}

USER QUESTION: {question}
Canonical JSON:"""
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": REASONING_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 512,
                },
            },
            timeout=LLM_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as exc:
        logger.error("LLM call failed: %s", exc)
        return None

def rewrite_query(question: str) -> dict:
    for attempt in range(2):
        logger.info("Rewriting query attempt %d for: %r", attempt + 1, question)
        raw_response = _call_llm(question)
        if not raw_response:
            continue
            
        try:
            # Basic parsing cleanup
            clean_json = raw_response
            if "```" in raw_response:
                clean_json = re.sub(r"```[a-zA-Z]*\n?", "", raw_response)
                clean_json = clean_json.replace("```", "").strip()
            
            data = json.loads(clean_json)
            
            # Validation
            mandatory_keys = ["intent", "entities", "relationships", "target", "output"]
            if not all(k in data for k in mandatory_keys):
                logger.warning("Attempt %d: Missing mandatory keys in JSON", attempt + 1)
                continue
            
            # Schema Compliance & Cleaning
            known_keys = {"intent", "entities", "relationships", "target", "output", "filters", "aggregation"}
            validated_data = {k: data[k] for k in mandatory_keys}
            for optional_key in ["filters", "aggregation"]:
                if optional_key in data:
                    validated_data[optional_key] = data[optional_key]
                else:
                    validated_data[optional_key] = "none" if optional_key == "aggregation" else {}

            # Relationship validation
            validated_data["relationships"] = [
                rel for rel in validated_data.get("relationships", []) 
                if rel in ALLOWED_RELATIONSHIPS
            ]
            
            return validated_data
            
        except (json.JSONDecodeError, Exception) as e:
            logger.error("Attempt %d failed to parse/validate: %s", attempt + 1, e)
            
    logger.error("All rewrite attempts failed. Returning fallback JSON.")
    return FALLBACK_JSON

class QueryRewriter:
    def rewrite(self, question: str) -> Dict[str, Any]:
        return rewrite_query(question)

query_rewriter = QueryRewriter()
