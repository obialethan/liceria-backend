from dotenv import dotenv_values  # Import dotenv_values to load .env directly
import pandas as pd
import psycopg2
from psycopg2 import sql
from time import time

# Load environment variables from .env file
env_config = dotenv_values(".env")

# === Database Config ===
DB_CONFIG = {
    "host": env_config.get("DB_HOST"),
    "port": int(env_config.get("DB_PORT", 5432)),
    "dbname": env_config.get("DB_NAME"),
    "user": env_config.get("DB_USER"),
    "password": env_config.get("DB_PASSWORD"),
}

CSV_FILE = "arXiv_scientific dataset.csv"
LOG_EVERY_N = 500  # Log progress every N records

# === Step 1: Connect to PostgreSQL ===
def connect_db():
    return psycopg2.connect(**DB_CONFIG)

# === Step 2: Create Table ===
def create_table(conn):
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS arxiv_papers (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                category_code TEXT,
                published_date DATE NOT NULL,
                updated_date DATE,
                authors TEXT,
                first_author TEXT,
                summary TEXT,
                summary_word_count INTEGER CHECK (summary_word_count >= 0)
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_category ON arxiv_papers(category);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_published_date ON arxiv_papers(published_date);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_first_author ON arxiv_papers(first_author);")
        conn.commit()

# === Step 3: Insert Data with Logging ===
def insert_data(conn, dataframe):
    total = len(dataframe)
    inserted = 0
    start = time()

    with conn.cursor() as cur:
        for i, row in dataframe.iterrows():
            try:
                cur.execute("""
                    INSERT INTO arxiv_papers (
                        id, title, category, category_code, published_date,
                        updated_date, authors, first_author, summary, summary_word_count
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO NOTHING;
                """, tuple(row))
                inserted += 1
            except Exception as e:
                print(f"Error inserting row {i}: {e}")

            if (i + 1) % LOG_EVERY_N == 0:
                print(f"[{i+1}/{total}] Inserted: {inserted} rows so far...")

        conn.commit()

    end = time()
    print(f"\n✅ Insertion complete: {inserted}/{total} rows inserted.")
    print(f"⏱️ Duration: {end - start:.2f} seconds")

# === Step 4: Run Everything ===
def main():
    print("📥 Loading CSV...")
    df = pd.read_csv(CSV_FILE, parse_dates=['published_date', 'updated_date'])
    print(f"🔢 Total records found: {len(df)}")

    print("🔌 Connecting to database...")
    conn = connect_db()

    print("🧱 Creating table and indexes if needed...")
    create_table(conn)

    print("🚀 Inserting data into database...")
    insert_data(conn, df)

    conn.close()
    print("🎉 All done!")

if __name__ == "__main__":
    main()
