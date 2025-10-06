"""
app.py
------
AWS Lambda handler for current mental health insights
endpoint: /mental-insights
"""

import json
import os

INSIGHTS_FILE = os.path.join(os.path.dirname(__file__), "mental_insights_updated.json")

def lambda_handler(event, context):
    """
    Returns the latest computed mental health insights.
    """
    with open(INSIGHTS_FILE) as f:
        insights = json.load(f)

    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(insights, indent=2)
    }

# Local testing
if __name__ == "__main__":
    print(lambda_handler({}, {}))
