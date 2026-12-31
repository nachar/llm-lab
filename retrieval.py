from database import get_connection

def retrieve_data(symbol):
    if not symbol:
        return {
            "symbol": None,
            "price_history": [],
            "intraday_history": [],
            "news": []
        }

    with get_connection() as connection:

        price_history = connection.execute("""
            SELECT symbol, datetime, open, high, low, close, volume
            FROM asset_price_history_yearly
            WHERE symbol = %s
            ORDER BY symbol, datetime ASC
        """, (symbol,)).fetchall()

        intraday_history = connection.execute("""
            SELECT symbol, datetime, open, high, low, close, volume
            FROM asset_price_history_daily
            WHERE symbol = %s
            ORDER BY symbol, datetime ASC
        """, (symbol,)).fetchall()

        news = connection.execute("""
            SELECT symbol, datetime, headline, summary
            FROM stock_news
            WHERE symbol = %s
            ORDER BY datetime DESC
            LIMIT 3
        """, (symbol,)).fetchall()

    return {
        "symbol": symbol,
        "price_history": price_history,
        "intraday_history": intraday_history,
        "news": news
    }
