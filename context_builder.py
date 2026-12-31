import json


def build_conclusion_messages(retrieved_data):
    context = json.dumps(
        retrieved_data,
        indent=2,
        default=str,
        ensure_ascii=False
    )
    symbol = retrieved_data.get("symbol") or "UNKNOWN"

    system_message = f"""
Assess only the supplied data. Give a brief qualitative view: favorable,
unfavorable, or uncertain. Output one short sentence in this format:
"SYMBOL {symbol}: [assessment]". Do not include numbers, prices, dates,
periods, explanations, or other symbols. Do not invent facts. If the data is
insufficient, say the outlook is uncertain.
"""

    user_message = f"""
SYMBOL: {symbol}
DATA:
{context}

Return only the brief conclusion.
"""

    return [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]


def build_messages(question, conclusions):
    conclusion_context = "\n\n".join(
        conclusion.strip()
        for conclusion in conclusions
        if isinstance(conclusion, str) and conclusion.strip()
    )

    system_message = """
Compare the supplied conclusions and choose the symbol with the most favorable
outlook. Use only those conclusions; do not add or assume facts. Reply briefly
with the winning symbol and a qualitative reason. Include no numbers, prices,
dates, or periods. If there is not enough evidence to distinguish them, say
so instead of inventing a winner.
"""

    user_message = f"""
USER QUESTION:
{question}

SYMBOL CONCLUSIONS:
{conclusion_context}

Compare the symbols and return the brief answer requested.
"""

    return [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]