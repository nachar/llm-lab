
from database import get_connection


def find_symbols(question):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT symbol FROM asset_price_history_yearly
            UNION
            SELECT symbol FROM asset_price_history_daily
            UNION
            SELECT symbol FROM stock_news
        """).fetchall()

    available_symbols = {row["symbol"] for row in rows}
    question_upper = question.upper()

    return [
        symbol
        for symbol in available_symbols
        if symbol.upper() in question_upper
    ]


def retrieve_data(question):
    symbols = find_symbols(question)

    if not symbols:
        return {
            "symbols": [],
            "price_history": [],
            "intraday_history": [],
            "news": []
        }

    with get_connection() as connection:

        price_history = connection.execute("""
            SELECT symbol, datetime, open, high, low, close, volume
            FROM asset_price_history_yearly
            WHERE symbol = ANY(%s)
            ORDER BY symbol, datetime ASC
        """, (symbols,)).fetchall()

        intraday_history = connection.execute("""
            SELECT symbol, datetime, open, high, low, close, volume
            FROM asset_price_history_daily
            WHERE symbol = ANY(%s)
            ORDER BY symbol, datetime ASC
        """, (symbols,)).fetchall()

        news = connection.execute("""
            SELECT symbol, datetime, headline, summary, source, url
            FROM stock_news
            WHERE symbol = ANY(%s)
            ORDER BY symbol, datetime DESC
        """, (symbols,)).fetchall()

    return {
        "symbols": symbols,
        "price_history": price_history,
        "intraday_history": intraday_history,
        "news": news
    }
