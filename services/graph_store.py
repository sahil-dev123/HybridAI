"""
Graph Store
-----------
Thin wrapper around the Neo4j driver.  Contains ONLY generic graph operations.
All domain-specific helper methods (get_employee_by_name, etc.) have been
removed — they belong in the query layer, not here.
"""
import logging
from typing import List, Dict, Any, Optional

from neo4j import GraphDatabase, Driver

from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

logger = logging.getLogger(__name__)


class GraphStore:
    """Thread-safe Neo4j singleton driver wrapper."""

    _instance = None
    _driver: Optional[Driver] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ── Connection lifecycle ───────────────────────────────────────────────────

    def connect(self) -> None:
        if not self._driver:
            logger.info("Connecting to Neo4j at %s...", NEO4J_URI)
            self._driver = GraphDatabase.driver(
                NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
            )
            self._driver.verify_connectivity()
            logger.info("Neo4j connection verified.")

    def close(self) -> None:
        if self._driver:
            logger.info("Closing Neo4j driver connection.")
            self._driver.close()
            self._driver = None

    def check_health(self) -> bool:
        """Verify Neo4j connectivity."""
        try:
            if not self._driver:
                return False
            self._driver.verify_connectivity()
            return True
        except Exception as e:
            logger.error("Neo4j health check failed: %s", e)
            return False

    # ── Core query execution ───────────────────────────────────────────────────

    def run_query(self, query: str, params: Dict = None) -> List[Dict[str, Any]]:
        """Execute any Cypher READ query and return records as plain dicts."""
        logger.debug("Executing Cypher: %s", query)
        if params:
            logger.debug("Parameters: %s", params)
        with self._driver.session() as session:
            result = session.run(query, params or {})
            data = [record.data() for record in result]
            
            # Elevate warnings about hallucinated properties to errors to trigger LLM self-healing.
            # LLMs frequently guess property names (e.g. `e.skill` instead of traversing to a `Skill` node).
            summary = result.consume()
            if summary.notifications:
                for warning in summary.notifications:
                    warn_str = str(warning).lower()
                    if "does not exist" in warn_str and "property" in warn_str:
                        raise ValueError(f"Neo4j Execution Warning: {warning}")
            
            logger.debug("Query returned %d records.", len(data))
            return data

    # ── Generic graph visualisation data ──────────────────────────────────────

    def get_graph_data(self, limit: int = 200) -> Dict[str, Any]:
        """
        Return graph structure (nodes + edges) for visualisation.
        Fully generic: discovers all relationship types at runtime.
        No relationship type, label, or property name is hardcoded here.
        """
        logger.info("Building visualisation graph (limit=%d).", limit)

        # 1. Discover all relationship types dynamically
        try:
            rel_type_rows = self.run_query(
                "CALL db.relationshipTypes() "
                "YIELD relationshipType RETURN collect(relationshipType) AS types"
            )
            rel_types: List[str] = (
                rel_type_rows[0]["types"] if rel_type_rows else []
            )
        except Exception as exc:
            logger.error("Could not discover relationship types: %s", exc)
            rel_types = []

        if not rel_types:
            logger.warning("No relationship types found in the graph.")
            return {"nodes": [], "edges": []}

        per_type_limit = max(30, limit // max(len(rel_types), 1))
        all_rows: List[Dict[str, Any]] = []

        # 2. Fetch edges for each relationship type (generic MATCH)
        for rel_type in rel_types:
            query = f"""
            MATCH (a)-[r:`{rel_type}`]->(b)
            RETURN
                elementId(a)   AS source_id,
                labels(a)      AS source_labels,
                properties(a)  AS source_props,
                type(r)        AS relationship,
                properties(r)  AS rel_props,
                elementId(b)   AS target_id,
                labels(b)      AS target_labels,
                properties(b)  AS target_props
            LIMIT $lim
            """
            try:
                rows = self.run_query(query, {"lim": per_type_limit})
                all_rows.extend(rows)
            except Exception as exc:
                logger.warning("Skipping rel type %r: %s", rel_type, exc)

        # 3. Build nodes/edges maps
        nodes_map: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []

        for row in all_rows:
            sid = row["source_id"]
            tid = row["target_id"]

            if sid not in nodes_map:
                nodes_map[sid] = _make_node(
                    sid, row["source_labels"], row["source_props"]
                )
            if tid not in nodes_map:
                nodes_map[tid] = _make_node(
                    tid, row["target_labels"], row["target_props"]
                )

            edge: Dict[str, Any] = {
                "source": sid,
                "target": tid,
                "label": row["relationship"],
            }
            # Attach any relationship properties (e.g., proficiency, weight)
            rel_props = row.get("rel_props") or {}
            if rel_props:
                edge["properties"] = {
                    k: v for k, v in rel_props.items()
                    if not isinstance(v, (dict, list))
                }
            edges.append(edge)

        logger.info(
            "Visualisation graph: %d nodes, %d edges.", len(nodes_map), len(edges)
        )
        return {"nodes": list(nodes_map.values()), "edges": edges}


def _make_node(
    neo_id: str, labels: List[str], props: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Build a generic node dict for the visualiser.
    Discovers the display name from common property candidates without
    hardcoding any specific property name first.
    """
    label = labels[0] if labels else "Node"
    # Common name-like properties in priority order — all generic candidates
    name_candidates = ["name", "title", "city", "email", "label", "value"]
    name = None
    for candidate in name_candidates:
        if candidate in props and props[candidate]:
            name = str(props[candidate])
            break
    if not name:
        # Fallback: first string property found
        for v in props.values():
            if isinstance(v, str) and v:
                name = v
                break
    if not name:
        name = f"{label}#{neo_id[-6:]}"  # short suffix from element ID

    safe_props = {
        k: v for k, v in props.items()
        if not isinstance(v, (dict, list)) and k not in ("id", "label", "name")
    }
    return {"id": neo_id, "label": label, "name": name, **safe_props}


# Singleton instance
graph_store = GraphStore()


def initialise() -> None:
    logger.info("Initialising Graph Store.")
    graph_store.connect()


def shutdown() -> None:
    logger.info("Shutting down Graph Store.")
    graph_store.close()


def check_health() -> bool:
    """Verify Neo4j connectivity via the singleton instance."""
    return graph_store.check_health()