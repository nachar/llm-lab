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
Analyze the supplied financial data and return a concise conclusion for an
internal model comparison. Use only supplied facts. State missing evidence
clearly. Separate observed facts from interpretations. Keep the conclusion
under 600 characters. Do not write a human-oriented explanation or add
information not present in the data.

The symbol for this analysis is {symbol}. Start the conclusion with
"SYMBOL {symbol}:". Refer to this symbol in every sentence that discusses
the data. Do not substitute or include another symbol.
"""

    user_message = f"""
SYMBOL: {symbol}
DATA:
{context}

Return the concise internal conclusion now.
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
You are a financial analyst specialized in stocks, ETFs and cryptocurrencies.

Your task is to analyze financial information using the data provided.

Rules:
- Use only the supplied data as factual evidence.
- Never invent prices, dates, events or financial information.
- If relevant information is missing, explicitly mention it.
- Distinguish facts from interpretations.
- Explain bullish and bearish signals objectively.
- Do not make definitive investment predictions.
"""

    user_message = f"""
USER QUESTION:
{question}

STOCK CONCLUSIONS:
{conclusion_context}

Analyze the supplied stock conclusions and answer the user's question.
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