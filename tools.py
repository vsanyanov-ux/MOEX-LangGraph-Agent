import requests
from langchain_core.tools import tool

@tool
def get_stock_price(ticker: str) -> str:
    """
    Retrieves the current market price for any stock ticker from the Moscow Exchange (MOEX).
    
    Use this for both Russian (SBER, GAZP) and US stocks (AAPL, MSFT) that might be on MOEX.
    
    Args:
        ticker (str): The stock ticker symbol to look up. Example: "SBER".
    """
    ticker = ticker.upper()
    
    url = f"https://iss.moex.com/iss/engines/stock/markets/shares/securities/{ticker}.json?iss.meta=off"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        marketdata = data.get("marketdata", {}).get("data", [])
        columns = data.get("marketdata", {}).get("columns", [])
        
        if not marketdata:
            return f"Error: No market data found for ticker '{ticker}' on MOEX."
            
        indices = {col: i for i, col in enumerate(columns)}
        
        # We look for the best board (TQBR) first, then others
        best_row = None
        for row in marketdata:
            board = row[indices.get("BOARDID")]
            if board == "TQBR":
                best_row = row
                break
        
        if not best_row:
            best_row = marketdata[0]
            
        # Price columns order of preference
        price_cols = ["LAST", "MARKETPRICE", "LCURRENTPRICE", "ADMITTEDQUOTE"]
        price = None
        for col in price_cols:
            idx = indices.get(col)
            if idx is not None:
                val = best_row[idx]
                if val is not None:
                    price = val
                    break
        
        if price is not None:
            return f"The current price of {ticker} on MOEX is {price} RUB."
        
        return f"Error: Price info not available for {ticker} on MOEX at the moment."
        
    except Exception as e:
        return f"Error fetching MOEX data for {ticker}: {str(e)}"
