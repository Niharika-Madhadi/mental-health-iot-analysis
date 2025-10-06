"""
app_history.py
--------------
AWS Lambda handler for querying the latest daily insight from SQLite
Endpoint: /mental-insights/history
"""

import json
import sqlite3
import os

DB_FILE = os.path.join(os.path.dirname(__file__), "data/insights.db")


def safe_parse(value):
    """Safely parse DB text to JSON; fallback to string-split if not JSON."""
    if value is None:
        return []
    try:
        return json.loads(value)
    except Exception:
        # fallback if stored as comma-separated string
        return [v.strip() for v in value.split(",")] if value else []


def lambda_handler(event, context):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()

        # Fetch only the most recent record
        c.execute("""
            SELECT date, top_features, correlations
            FROM daily_insights
            ORDER BY date DESC
            LIMIT 1
        """)
        row = c.fetchone()
        conn.close()

        if not row:
            return {
                "statusCode": 404,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"error": "No records found"}, indent=2)
            }

        # Transform into JSON response
        latest_record = {
            "date": row[0],
            "top_features": safe_parse(row[1]),
            "correlations": safe_parse(row[2])
        }

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(latest_record, indent=2)
        }

    except sqlite3.Error as e:
        # Handle DB issues gracefully
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": f"Database error: {e}"}, indent=2)
        }


if __name__ == "__main__":
    # Local testing
    print(lambda_handler({}, {}))
