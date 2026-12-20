import json


def build_messages(question, retrieved_data):

    context = json.dumps(
        retrieved_data,
        indent=2,
        default=str,
        ensure_ascii=False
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

RETRIEVED FINANCIAL DATA:
{context}

Analyze the available information and answer the user's question.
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