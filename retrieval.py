from database import get_connection

def retrieve_data(symbols):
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
            SELECT symbol, datetime, headline, summary
            FROM stock_news
            WHERE symbol = ANY(%s)
            ORDER BY datetime DESC
            LIMIT 3
        """, (symbols,)).fetchall()

    return {
        "symbols": symbols,
        "price_history": price_history,
        "intraday_history": intraday_history,
        "news": news
    }
