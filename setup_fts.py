import psycopg2
import logging
import sys
import os

from config import (
    POSTGRES_DB,
    POSTGRES_USER,
    POSTGRES_PASSWORD,
    POSTGRES_HOST,
    POSTGRES_PORT
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_fts_table():
    try:
        logger.info("Connecting to PostgreSQL...")
        conn = psycopg2.connect(
            dbname=POSTGRES_DB,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            host=POSTGRES_HOST,
            port=POSTGRES_PORT
        )
        conn.autocommit = True
        cur = conn.cursor()

        logger.info("Dropping old table if it exists (schema migration)...")
        cur.execute("DROP TABLE IF EXISTS document_chunks CASCADE;")
        cur.execute("DROP TABLE IF EXISTS documents CASCADE;")

        logger.info("Creating 'documents' table...")
        cur.execute("""
            CREATE TABLE documents (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                source_name VARCHAR(255) UNIQUE NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                metadata JSONB DEFAULT '{}'::jsonb
            );
        """)

        logger.info("Creating 'document_chunks' table with generated tsvector...")
        cur.execute("""
            CREATE TABLE document_chunks (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page_number INTEGER,
                chunk_order INTEGER NOT NULL,
                content TEXT NOT NULL,
                tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)

        logger.info("Adding optimized indexes...")
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv ON document_chunks USING GIN(tsv);
            CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_order ON document_chunks (document_id, chunk_order);
            CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_page ON document_chunks (document_id, page_number);
        """)

        logger.info("PostgreSQL FTS setup complete.")
        cur.close()
        conn.close()
    except Exception as e:
        logger.error("Failed to setup PostgreSQL FTS: %s", e)
        sys.exit(1)

if __name__ == "__main__":
    setup_fts_table()
