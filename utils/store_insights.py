"""
store_insights.py
-----------------
Store daily computed insights into SQLite (for local testing/storage).
"""

import json
import sqlite3
import datetime
import os
import datetime

DB_FILE = os.path.join(os.path.dirname(__file__), "../py-lambda/data/insights.db")
INSIGHTS_FILE = os.path.join(os.path.dirname(__file__), "mental_insights_updated.json")


def get_db_connection():
    # Connects to the database file. If it doesn't exist, it is created.
    return sqlite3.connect(DB_FILE)


def store_daily_insights():
    try:
        with open(INSIGHTS_FILE) as f:
            health_insights = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: Insights file not found at {INSIGHTS_FILE}. Run compute_insights.py first.")
        return

    conn = get_db_connection()
    cur = conn.cursor()

    # 1. Ensure table exists (Columns are TEXT to store JSON strings)
    # This definition is SQLite compatible.
    cur.execute("""
        CREATE TABLE IF NOT EXISTS daily_insights (
            id TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            top_features TEXT NOT NULL,
            correlations TEXT NOT NULL
        );
    """)

    today = datetime.date.today().strftime("%Y-%m-%d")
    
    # 2. Convert dictionary/list data to JSON strings for storage in TEXT columns
    # We explicitly cast to str to avoid "datatype mismatch" errors in sqlite3.
    top_features_json = str(json.dumps(health_insights.get('top_stress_features', [])))
    correlations_json = str(json.dumps(health_insights.get('correlations', {})))
    
    record_id = f"{today}_{datetime.datetime.now().timestamp()}"

    # 3. Insert the new insights record
    cur.execute("""
        INSERT INTO daily_insights (id, date, top_features, correlations)
        VALUES (?, ?, ?, ?);
    """, (record_id, today, top_features_json, correlations_json))

    conn.commit()
    cur.close()
    conn.close()

    print(f"✅ Daily insights stored successfully to SQLite for date={today}")


if __name__ == "__main__":
    store_daily_insights()