from dotenv import dotenv_values  # Load .env variables
import psycopg2
from psycopg2 import sql

# === Load environment variables ===
env_config = dotenv_values(".env")

DB_CONFIG = {
    "host": env_config.get("DB_HOST"),
    "port": int(env_config.get("DB_PORT", 5432)),
    "dbname": env_config.get("DB_NAME"),
    "user": env_config.get("DB_USER"),
    "password": env_config.get("DB_PASSWORD"),
}

# === Connect to PostgreSQL ===
def connect_db():
    return psycopg2.connect(**DB_CONFIG)

# === Add tsvector column (trigger-based) ===
def add_fts_column_and_trigger(conn):
    with conn.cursor() as cur:
        # 1. Add the tsvector column if it doesn't exist
        cur.execute(
            """
            ALTER TABLE arxiv_papers
            ADD COLUMN IF NOT EXISTS fts_vector tsvector;
            """
        )

        # 2. Create or replace the trigger function
        cur.execute(
            """
            CREATE OR REPLACE FUNCTION arxiv_papers_fts_trigger() RETURNS trigger AS $$
            BEGIN
                NEW.fts_vector :=
                    setweight(to_tsvector('english', coalesce(NEW.title, '')), 'A') ||
                    setweight(to_tsvector('english', coalesce(NEW.summary, '')), 'B');
                RETURN NEW;
            END
            $$ LANGUAGE plpgsql;
            """
        )

        # 3. Drop old trigger if exists and create a new one
        cur.execute("DROP TRIGGER IF EXISTS tsvectorupdate ON arxiv_papers;")
        cur.execute(
            """
            CREATE TRIGGER tsvectorupdate
            BEFORE INSERT OR UPDATE ON arxiv_papers
            FOR EACH ROW EXECUTE FUNCTION arxiv_papers_fts_trigger();
            """
        )

        conn.commit()

# === Populate fts_vector for existing rows ===
def populate_fts(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE arxiv_papers
            SET fts_vector =
                setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                setweight(to_tsvector('english', coalesce(summary, '')), 'B');
            """
        )
        conn.commit()

# === Create GIN index on the new column ===
def create_fts_index(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_fts_vector
            ON arxiv_papers USING GIN (fts_vector);
            """
        )
        conn.commit()

# === Main entrypoint ===
def main():
    print("🔌 Connecting to database...")
    conn = connect_db()

    print("🛠️  Adding FTS column and trigger...")
    add_fts_column_and_trigger(conn)

    print("🔄 Populating existing rows...")
    populate_fts(conn)

    print("🏷️  Creating GIN index...")
    create_fts_index(conn)

    conn.close()
    print("✅ Full-text search preprocessing complete.")

if __name__ == "__main__":
    main()
