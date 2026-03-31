import logging
import psycopg2
from psycopg2.extras import RealDictCursor
from typing import Dict, Any
from decimal import Decimal
from config import *
from services.graph_store import graph_store

logger = logging.getLogger(__name__)


class DBToGraphSync:

    def connect_postgres(self):
        logger.info("Connecting to PostgreSQL database: %s at %s:%s", POSTGRES_DB, POSTGRES_HOST, POSTGRES_PORT)
        return psycopg2.connect(
            dbname=POSTGRES_DB,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            cursor_factory=RealDictCursor
        )

    def _normalize(self, rows):
        """
        Convert Decimal → float for Neo4j compatibility
        """
        logger.debug("Normalizing %d rows of database results.", len(rows))
        for row in rows:
            for k, v in row.items():
                if isinstance(v, Decimal):
                    row[k] = float(v)
        return rows

    def sync_data(self) -> Dict[str, Any]:
        """
        Perform a full synchronization from PostgreSQL to Neo4j.
        """
        logger.info("Starting Full Database Synchronization (Postgres -> Neo4j).")
        try:
            conn = self.connect_postgres()
            cur = conn.cursor()

            # ── FETCH ─────────────────────────
            logger.info("Fetching data from PostgreSQL...")

            logger.debug("Fetching Departments...")
            cur.execute("SELECT department_id AS id, department_name AS name FROM departments")
            departments = self._normalize(cur.fetchall())

            logger.debug("Fetching Employees...")
            cur.execute("""
                SELECT employee_id AS id, name, email, department_id, role_id, location_id, project_id 
                FROM employees
            """)
            employees = self._normalize(cur.fetchall())

            logger.debug("Fetching Roles...")
            cur.execute("SELECT role_id AS id, role_name AS name, salary FROM roles")
            roles = self._normalize(cur.fetchall())

            logger.debug("Fetching Locations...")
            cur.execute("SELECT location_id AS id, city, country FROM locations")
            locations = self._normalize(cur.fetchall())

            logger.debug("Fetching Projects...")
            cur.execute("SELECT project_id AS id, project_name AS name, budget FROM projects")
            projects = self._normalize(cur.fetchall())

            logger.debug("Fetching Skills...")
            cur.execute("SELECT skill_id AS id, skill_name AS name FROM skills")
            skills = self._normalize(cur.fetchall())

            logger.debug("Fetching Managers...")
            cur.execute("""
                SELECT employee_id, manager_id FROM employee_manager WHERE manager_id IS NOT NULL
            """)
            managers = self._normalize(cur.fetchall())

            logger.debug("Fetching Employee-Skill mapping...")
            cur.execute("SELECT employee_id, skill_id, proficiency_level FROM employee_skills")
            employee_skills = self._normalize(cur.fetchall())

            logger.debug("Fetching Collaborations...")
            cur.execute("SELECT emp1_id, emp2_id, project_id FROM employee_collaboration")
            collaborations = self._normalize(cur.fetchall())

            cur.close()
            conn.close()
            logger.info("Data extracted from Postgres successfully.")

            # ── NEO4J CONNECTION ─────────────────────────
            logger.info("Initializing Neo4j Graph Store for ingestion.")
            graph_store.connect()

            # ── NODES ─────────────────────────
            logger.info("Synchronizing Nodes...")

            logger.info("Syncing %d Departments...", len(departments))
            graph_store.run_query("""
            UNWIND $data AS row
            MERGE (d:Department {id: row.id})
            SET d.name = row.name
            """, {"data": departments})

            logger.info("Syncing %d Roles...", len(roles))
            graph_store.run_query("""
            UNWIND $data AS row
            MERGE (r:Role {id: row.id})
            SET r.name = row.name, r.salary = row.salary
            """, {"data": roles})

            logger.info("Syncing %d Locations...", len(locations))
            graph_store.run_query("""
            UNWIND $data AS row
            MERGE (l:Location {id: row.id})
            SET l.city = row.city, l.country = row.country
            """, {"data": locations})

            logger.info("Syncing %d Projects...", len(projects))
            graph_store.run_query("""
            UNWIND $data AS row
            MERGE (p:Project {id: row.id})
            SET p.name = row.name, p.budget = row.budget
            """, {"data": projects})

            logger.info("Syncing %d Skills...", len(skills))
            graph_store.run_query("""
            UNWIND $data AS row
            MERGE (s:Skill {id: row.id})
            SET s.name = row.name
            """, {"data": skills})

            logger.info("Syncing %d Employees...", len(employees))
            graph_store.run_query("""
            UNWIND $data AS row
            MERGE (e:Employee {id: row.id})
            SET e.name = row.name, e.email = row.email
            """, {"data": employees})

            # ── RELATIONSHIPS ─────────────────
            logger.info("Synchronizing Relationships...")

            logger.info("Syncing WORKS_IN relationships...")
            graph_store.run_query("""
            UNWIND $data AS row
            MATCH (e:Employee {id: row.id}), (d:Department {id: row.department_id})
            MERGE (e)-[:WORKS_IN]->(d)
            """, {"data": employees})

            logger.info("Syncing HAS_ROLE relationships...")
            graph_store.run_query("""
            UNWIND $data AS row
            MATCH (e:Employee {id: row.id}), (r:Role {id: row.role_id})
            MERGE (e)-[:HAS_ROLE]->(r)
            """, {"data": employees})

            logger.info("Syncing LOCATED_IN relationships...")
            graph_store.run_query("""
            UNWIND $data AS row
            MATCH (e:Employee {id: row.id}), (l:Location {id: row.location_id})
            MERGE (e)-[:LOCATED_IN]->(l)
            """, {"data": employees})

            logger.info("Syncing WORKS_ON relationships...")
            graph_store.run_query("""
            UNWIND $data AS row
            MATCH (e:Employee {id: row.id}), (p:Project {id: row.project_id})
            MERGE (e)-[:WORKS_ON]->(p)
            """, {"data": employees})

            logger.info("Syncing REPORTS_TO relationships...")
            graph_store.run_query("""
            UNWIND $data AS row
            MATCH (e:Employee {id: row.employee_id}), (m:Employee {id: row.manager_id})
            MERGE (m)-[:REPORTS_TO]->(e)
            """, {"data": managers})

            logger.info("Syncing HAS_SKILL relationships...")
            graph_store.run_query("""
            UNWIND $data AS row
            MATCH (e:Employee {id: row.employee_id}), (s:Skill {id: row.skill_id})
            MERGE (e)-[:HAS_SKILL {level: row.proficiency_level}]->(s)
            """, {"data": employee_skills})

            logger.info("Syncing COLLABORATES_WITH relationships...")
            graph_store.run_query("""
            UNWIND $data AS row
            MATCH (e1:Employee {id: row.emp1_id}), (e2:Employee {id: row.emp2_id}), (p:Project {id: row.project_id})
            MERGE (e1)-[:COLLABORATES_WITH {project: p.name}]->(e2)
            """, {"data": collaborations})

            logger.info("Successfully synchronized %d records to Neo4j.", len(employees))
            return {
                "status": "success",
                "employees": len(employees),
                "departments": len(departments)
            }

        except Exception as e:
            logger.error("Data Synchronization FAILED: %s", e)
            logger.exception("Traceback:")
            return {"status": "error", "message": str(e)}


sync_service = DBToGraphSync()