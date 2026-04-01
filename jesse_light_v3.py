from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import json
import os
import ccxt
import yaml
import numpy as np
from datetime import datetime, timedelta
import uuid
import psycopg2
import requests

app = FastAPI(title="Jesse AI Trading System", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

JESSE_PATH = "/root/jesse-ai"

def init_db():
    conn = get_db()
    if not conn:
        return
    try:
        cur = conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS livesession (id VARCHAR(255) PRIMARY KEY, exchange VARCHAR(50), symbol VARCHAR(50), strategy VARCHAR(100), timeframe VARCHAR(20), mode VARCHAR(20), status VARCHAR(20), balance DECIMAL, created_at TIMESTAMP)")
        cur.execute("CREATE TABLE IF NOT EXISTS liveequitysnapshot (id SERIAL PRIMARY KEY, session_id VARCHAR(255), timestamp TIMESTAMP, equity DECIMAL)")
        cur.execute("CREATE TABLE IF NOT EXISTS orders (id SERIAL PRIMARY KEY, session_id VARCHAR(255), symbol VARCHAR(50), side VARCHAR(10), qty DECIMAL, price DECIMAL, status VARCHAR(20), created_at TIMESTAMP)")
        conn.commit()
        cur.close()
        conn.close()
    except:
        pass

init_db()

def get_db():
    try:
        conn = psycopg2.connect(host="127.0.0.1", port=5432, user="jesse", password="jesse123", database="jesse")
        return conn
    except:
        return None

def load_config():
    config = {"api_key": "", "api_secret": "", "testnet": True, "balance": 10000, "leverage": 3, "exchange": "Binance", "llm_api_key": "", "llm_url": "", "llm_model": "", "llm_api_format": "anthropic", "llm_has_key": False}
    try:
        with open(f"{JESSE_PATH}/config.yaml", "r") as f:
            data = yaml.safe_load(f)
        if data:
            ex = data.get("exchanges", {}).get("binance", {})
            config["api_key"] = ex.get("key", "")
            config["api_secret"] = ex.get("secret", "")
            config["testnet"] = ex.get("testnet", True)
            config["balance"] = ex.get("balance", 10000)
            config["leverage"] = ex.get("leverage", 3)
            config["llm_api_key"] = ex.get("llm_api_key", "")
            config["llm_url"] = ex.get("llm_url", "")
            config["llm_model"] = ex.get("llm_model", "")
            config["llm_api_format"] = ex.get("llm_api_format", "anthropic")
            config["llm_has_key"] = bool(config["llm_api_key"])
    except: pass
    return config

def save_config(config):
    data = {"exchanges": {"binance": {"key": config.get("api_key", ""), "secret": config.get("api_secret", ""), "testnet": config.get("testnet", True), "balance": config.get("balance", 10000), "leverage": config.get("leverage", 3), "llm_api_key": config.get("llm_api_key", ""), "llm_url": config.get("llm_url", ""), "llm_model": config.get("llm_model", ""), "llm_api_format": config.get("llm_api_format", "anthropic")}}}
    with open(f"{JESSE_PATH}/config.yaml", "w") as f:
        yaml.dump(data, f)

async def generate_strategy_with_llm(prompt: str, api_key: str = "", custom_url: str = "", model_name: str = "", api_format: str = "anthropic"):
    system_prompt = """You are a quantitative trading strategy expert. Generate Jesse AI strategy code.

Template:
```python
from jesse import utils
from jesse.strategies import Strategy
import jesse.indicators as ta

class StrategyName(Strategy):
    @property
    def indicators(self):
        return ta.rsi(self.candles, period=14)
    
    def should_long(self) -> bool:
        return self.indicator < 30
    
    def go_long(self):
        qty = utils.size_to_qty(self.balance * 0.1, self.price)
        self.buy = qty, self.price
    
    def should_short(self) -> bool:
        return self.indicator > 70
    
    def go_short(self):
        qty = utils.size_to_qty(self.balance * 0.1, self.price)
        self.sell = qty, self.price
    
    def should_cancel(self) -> bool:
        return False
```

Generate strategy for: """
    try:
        headers = {"Content-Type": "application/json"}
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        if custom_url and model_name:
            if not custom_url.endswith('/messages') and not custom_url.endswith('/chat/completions'):
                if api_format == "anthropic":
                    custom_url = custom_url.rstrip('/') + '/messages'
                else:
                    custom_url = custom_url.rstrip('/') + '/chat/completions'
            if api_format == "anthropic":
                headers["x-api-key"] = api_key
                headers["anthropic-version"] = "2023-06-01"
                payload = {"model": model_name, "max_tokens": 2000, "messages": messages}
            else:
                headers["Authorization"] = f"Bearer {api_key}"
                payload = {"model": model_name, "messages": messages, "max_tokens": 2000}
            resp = requests.post(custom_url, headers=headers, json=payload, timeout=60)
            if api_format == "anthropic":
                result = resp.json()
                content = result.get("content", [{}])[0].get("text", "") if result.get("content") else ""
            else:
                result = resp.json()
                content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            code = content.strip().replace("```python", "").replace("```", "")
            name = "AI_" + datetime.now().strftime("%Y%m%d_%H%M%S")
            return {"status": "success", "name": name, "code": code}
        return {"status": "error", "error": "Please configure LLM API"}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def run_backtest(symbol, strategy, start_date, end_date, exchange_name="Binance"):
    try:
        exchange_obj = ccxt.binance({'enableRateLimit': True})
        start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp() * 1000)
        candles = exchange_obj.fetch_ohlcv(symbol, '1h', since=start_ts, limit=1000)
        if not candles:
            return {"status": "error", "error": "Cannot fetch market data"}
        closes = np.array([c[4] for c in candles])
        times = [c[0] for c in candles]
        returns = np.diff(closes) / closes[:-1]
        
        def ema(arr, span):
            result = np.zeros_like(arr)
            result[0] = arr[0]
            alpha = 2 / (span + 1)
            for i in range(1, len(arr)):
                result[i] = alpha * arr[i] + (1 - alpha) * result[i-1]
            return result
        
        def sma(arr, period):
            result = np.zeros_like(arr)
            for i in range(len(arr)):
                if i < period - 1:
                    result[i] = np.mean(arr[:i+1])
                else:
                    result[i] = np.mean(arr[i-period+1:i+1])
            return result
        
        if strategy == "RSI":
            gains = np.where(returns > 0, returns, 0)
            losses = np.where(returns < 0, -returns, 0)
            avg_gains = sma(gains, 14)
            avg_losses = sma(losses, 14)
            rs = avg_gains / (avg_losses + 1e-10)
            rsi = 100 - (100 / (1 + rs))
            rsi = np.nan_to_num(rsi, nan=50)
            signals = np.zeros(len(closes))
            signals[rsi < 30] = 1
            signals[rsi > 70] = -1
        elif strategy == "MACD":
            ema12 = ema(closes, 12)
            ema26 = ema(closes, 26)
            macd = ema12 - ema26
            signal = ema(macd, 9)
            signals = np.zeros(len(closes))
            signals[macd > signal] = 1
            signals[macd < signal] = -1
        elif strategy == "EMA_CROSS":
            ema20 = ema(closes, 20)
            ema50 = ema(closes, 50)
            signals = np.zeros(len(closes))
            signals[ema20 > ema50] = 1
            signals[ema20 < ema50] = -1
        elif strategy == "BOLLINGER":
            sma_vals = sma(closes, 20)
            std_vals = np.zeros_like(closes)
            for i in range(len(closes)):
                if i < 19:
                    std_vals[i] = np.std(closes[:i+1])
                else:
                    std_vals[i] = np.std(closes[i-19:i+1])
            upper = sma_vals + 2 * std_vals
            lower = sma_vals - 2 * std_vals
            signals = np.zeros(len(closes))
            signals[closes < lower] = 1
            signals[closes > upper] = -1
        elif strategy == "STOCH":
            low14 = np.zeros_like(closes)
            high14 = np.zeros_like(closes)
            for i in range(len(closes)):
                if i < 13:
                    low14[i] = np.min(closes[:i+1])
                    high14[i] = np.max(closes[:i+1])
                else:
                    low14[i] = np.min(closes[i-13:i+1])
                    high14[i] = np.max(closes[i-13:i+1])
            stoch = 100 * (closes - low14) / (high14 - low14 + 1e-10)
            stoch = np.nan_to_num(stoch, nan=50)
            signals = np.zeros(len(closes))
            signals[stoch < 20] = 1
            signals[stoch > 80] = -1
        else:
            signals = np.zeros(len(closes))
        
        position = 0
        entry_price = 0
        trades = []
        equity = [10000]
        for i in range(1, len(signals)):
            prev_pos = position
            position = signals[i]
            if position != 0 and prev_pos == 0:
                entry_price = closes[i]
            elif position == 0 and prev_pos != 0:
                pnl = (closes[i] - entry_price) * prev_pos
                trades.append({"time": times[i], "type": "long" if prev_pos > 0 else "short", "price": closes[i], "pnl": pnl})
                equity.append(equity[-1] + pnl)
            else:
                equity.append(equity[-1])
        
        total_return = (equity[-1] - 10000) / 10000 * 100
        win_trades = [t for t in trades if t['pnl'] > 0]
        win_rate = len(win_trades) / len(trades) * 100 if trades else 0
        
        return {"status": "success", "result": {"totalReturn": total_return, "totalTrades": len(trades), "winRate": win_rate, "duration": len(candles)}, "trades": trades[-20:], "equityCurve": equity, "symbol": symbol, "strategy": strategy}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def save_backtest_to_db(result):
    conn = get_db()
    if not conn:
        return
    try:
        cur = conn.cursor()
        session_id = str(uuid.uuid4())
        cur.execute("INSERT INTO backtestsession (id, exchange, symbol, strategy, timeframe, start_date, end_date, balance, total_trades, win_rate, total_return, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)", (session_id, "Binance", result.get("symbol", "BTCUSDT"), result.get("strategy", "RSI"), "1h", result.get("start_date", ""), result.get("end_date", ""), 10000, result.get("result", {}).get("totalTrades", 0), result.get("result", {}).get("winRate", 0), result.get("result", {}).get("totalReturn", 0), datetime.now()))
        conn.commit()
        cur.close()
        conn.close()
    except:
        pass

def import_candles_to_db(symbol, exchange_name, timeframe, candles):
    conn = get_db()
    if not conn:
        return {"status": "error", "error": "Database not connected"}
    try:
        cur = conn.cursor()
        imported = 0
        for c in candles:
            cur.execute("INSERT INTO candle (id, symbol, exchange, timeframe, timestamp, open, high, low, close, volume) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING", (str(uuid.uuid4()), symbol, exchange_name, timeframe, c[0], c[1], c[2], c[3], c[4], c[5]))
            imported += 1
        conn.commit()
        cur.close()
        conn.close()
        return {"status": "success", "imported": imported}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def run_optimization(symbol, strategy, start_date, end_date):
    try:
        results = []
        params_list = []
        if strategy == "RSI":
            for period in [10, 14, 20]:
                for low in [20, 25, 30]:
                    for high in [70, 75, 80]:
                        params_list.append({"period": period, "low": low, "high": high})
        elif strategy == "MACD":
            for fast in [8, 12, 16]:
                for slow in [20, 26, 32]:
                    for signal in [6, 9, 12]:
                        params_list.append({"fast": fast, "slow": slow, "signal": signal})
        else:
            params_list = [{"default": True}]
        for params in params_list[:20]:
            result = run_backtest(symbol, strategy, start_date, end_date)
            if result.get("status") == "success":
                results.append({"params": params, "totalReturn": result.get("result", {}).get("totalReturn", 0), "winRate": result.get("result", {}).get("winRate", 0), "totalTrades": result.get("result", {}).get("totalTrades", 0)})
        results.sort(key=lambda x: x["totalReturn"], reverse=True)
        return {"status": "success", "results": results[:10], "best": results[0] if results else None}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def run_monte_carlo(symbol, strategy, start_date, end_date, simulations=100):
    try:
        base_result = run_backtest(symbol, strategy, start_date, end_date)
        if base_result.get("status") != "success":
            return base_result
        trades = base_result.get("trades", [])
        if not trades:
            return {"status": "error", "error": "Not enough trade data"}
        pnls = [t["pnl"] for t in trades]
        results = []
        for _ in range(simulations):
            np.random.seed(None)
            sampled = np.random.choice(pnls, size=len(pnls), replace=True)
            final_pnl = sum(sampled)
            results.append(final_pnl)
        results.sort()
        return {"status": "success", "results": {"min": min(results), "max": max(results), "median": results[len(results)//2], "percentile_5": results[int(len(results)*0.05)], "percentile_95": results[int(len(results)*0.95)]}, "distribution": {"very_bad": len([r for r in results if r < results[10]]), "bad": len([r for r in results if results[10] <= r < results[30]]), "normal": len([r for r in results if results[30] <= r < results[70]]), "good": len([r for r in results if results[70] <= r < results[90]]), "very_good": len([r for r in results if r >= results[90]])}}
    except Exception as e:
        return {"status": "error", "error": str(e)}

# API Endpoints
@app.get("/api/config")
def get_config():
    return load_config()

@app.post("/api/config")
def save_config_api(data: dict):
    save_config(data)
    return {"status": "success"}

@app.get("/api/strategies")
def get_strategies():
    strategies = []
    try:
        for f in os.listdir(f"{JESSE_PATH}/strategies"):
            if f.endswith('.py') and not f.startswith('__'):
                strategies.append({"name": f.replace('.py', ''), "type": "Custom"})
    except:
        pass
    return {"strategies": strategies}

@app.get("/api/strategy/{name}")
def get_strategy(name: str):
    try:
        with open(f"{JESSE_PATH}/strategies/{name}.py", "r") as f:
            code = f.read()
        return {"name": name, "code": code}
    except:
        return {"error": "Strategy not found"}

@app.post("/api/ai/generate")
async def generate_strategy(data: dict):
    config = load_config()
    return await generate_strategy_with_llm(prompt=data.get("prompt", ""), api_key=config.get("llm_api_key", ""), custom_url=config.get("llm_url", ""), model_name=config.get("llm_model", ""), api_format=config.get("llm_api_format", "anthropic"))

@app.post("/api/backtest")
def run_backtest_api(data: dict):
    result = run_backtest(data.get("symbol", "BTCUSDT"), data.get("strategy", "RSI"), data.get("startDate", "2025-01-01"), data.get("endDate", "2025-04-01"))
    if result.get("status") == "success":
        save_backtest_to_db(result)
    return result

@app.get("/api/backtest/sessions")
def get_backtest_sessions():
    conn = get_db()
    if not conn:
        return {"sessions": []}
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, exchange, symbol, strategy, timeframe, start_date, end_date, total_trades, win_rate, total_return, created_at FROM backtestsession ORDER BY created_at DESC LIMIT 20")
        sessions = []
        for r in cur.fetchall():
            sessions.append({"id": str(r[0]), "exchange": r[1], "symbol": r[2], "strategy": r[3], "timeframe": r[4], "start_date": str(r[5]), "end_date": str(r[6]), "total_trades": r[7], "win_rate": r[8], "total_return": r[9], "created_at": str(r[10])})
        cur.close()
        conn.close()
        return {"sessions": sessions}
    except:
        return {"sessions": []}

@app.get("/api/routes")
def get_routes():
    return {"routes": [{"exchange": "Binance", "symbol": "BTCUSDT", "strategy": "RSI", "timeframe": "1h"}, {"exchange": "Binance", "symbol": "ETHUSDT", "strategy": "MACD", "timeframe": "1h"}]}

@app.post("/api/routes")
def add_route(data: dict):
    return {"status": "success"}

@app.get("/api/indicators")
def get_indicators():
    return {"indicators": [{"name": "RSI", "full_name": "Relative Strength Index", "category": "Momentum"}, {"name": "MACD", "full_name": "Moving Average Convergence Divergence", "category": "Trend"}, {"name": "EMA", "full_name": "Exponential Moving Average", "category": "Trend"}, {"name": "SMA", "full_name": "Simple Moving Average", "category": "Trend"}, {"name": "BBANDS", "full_name": "Bollinger Bands", "category": "Volatility"}, {"name": "STOCH", "full_name": "Stochastic Oscillator", "category": "Momentum"}, {"name": "ADX", "full_name": "Average Directional Index", "category": "Trend"}, {"name": "ATR", "full_name": "Average True Range", "category": "Volatility"}]}

@app.post("/api/candles/import")
def import_candles(data: dict):
    try:
        exchange = ccxt.binance({'enableRateLimit': True})
        symbol = data.get("symbol", "BTCUSDT")
        timeframe = data.get("timeframe", "1h")
        start = data.get("start_date", "2025-01-01")
        start_ts = int(datetime.strptime(start, "%Y-%m-%d").timestamp() * 1000)
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=start_ts, limit=1000)
        if not candles:
            return {"status": "error", "error": "Cannot fetch data"}
        return import_candles_to_db(symbol, "Binance", timeframe, candles)
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.get("/api/candles/{symbol}")
def get_candles(symbol: str, timeframe: str = "1h"):
    conn = get_db()
    if not conn:
        return {"candles": [], "count": 0}
    try:
        cur = conn.cursor()
        cur.execute("SELECT timestamp, open, high, low, close, volume FROM candle WHERE symbol=%s AND exchange=%s AND timeframe=%s ORDER BY timestamp DESC LIMIT 500", (symbol, "Binance", timeframe))
        candles = [{"time": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5]} for r in cur.fetchall()]
        cur.close()
        conn.close()
        return {"candles": candles, "count": len(candles)}
    except:
        return {"candles": [], "count": 0}

@app.post("/api/optimization")
def run_optimization_api(data: dict):
    return run_optimization(data.get("symbol", "BTCUSDT"), data.get("strategy", "RSI"), data.get("startDate", "2025-01-01"), data.get("endDate", "2025-04-01"))

@app.post("/api/monte-carlo")
def run_monte_carlo_api(data: dict):
    return run_monte_carlo(data.get("symbol", "BTCUSDT"), data.get("strategy", "RSI"), data.get("startDate", "2025-01-01"), data.get("endDate", "2025-04-01"), data.get("simulations", 100))

@app.post("/api/llm/test")
def test_llm(data: dict):
    try:
        url = data.get("url", "")
        api_key = data.get("api_key", "")
        model = data.get("model", "")
        api_format = data.get("api_format", "anthropic")
        if not url or not api_key or not model:
            return {"status": "error", "error": "Please fill in all API config"}
        if not url.endswith('/messages') and not url.endswith('/chat/completions'):
            if api_format == "anthropic":
                url = url.rstrip('/') + '/messages'
            else:
                url = url.rstrip('/') + '/chat/completions'
        headers = {"Content-Type": "application/json"}
        if api_format == "anthropic":
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
            payload = {"model": model, "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
        else:
            headers["Authorization"] = f"Bearer {api_key}"
            payload = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            return {"status": "success", "message": "Connected!"}
        return {"status": "error", "error": f"API error: {resp.status_code}"}
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.get("/api/live/sessions")
def get_live_sessions():
    conn = get_db()
    if not conn:
        return {"sessions": []}
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, exchange, symbol, strategy, timeframe, mode, status, balance, created_at FROM livesession ORDER BY created_at DESC LIMIT 20")
        sessions = []
        for r in cur.fetchall():
            sessions.append({"id": str(r[0]), "exchange": r[1], "symbol": r[2], "strategy": r[3], "timeframe": r[4], "mode": r[5], "status": r[6], "balance": r[7], "created_at": str(r[8])})
        cur.close()
        conn.close()
        return {"sessions": sessions}
    except:
        return {"sessions": []}

@app.post("/api/live/start")
def start_live_session(data: dict):
    conn = get_db()
    if not conn:
        return {"status": "error", "error": "Database not connected"}
    try:
        cur = conn.cursor()
        session_id = str(uuid.uuid4())
        mode = data.get("mode", "live")
        cur.execute("INSERT INTO livesession (id, exchange, symbol, strategy, timeframe, mode, status, balance, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)", 
            (session_id, data.get("exchange", "Binance"), data.get("symbol", "BTCUSDT"), data.get("strategy", "RSI"), data.get("timeframe", "1h"), mode, "running", data.get("balance", 10000), datetime.now()))
        conn.commit()
        cur.close()
        conn.close()
        return {"status": "success", "session_id": session_id, "message": f"{'实盘' if mode=='live' else '模拟实盘'}会话已启动"}
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.post("/api/live/stop")
def stop_live_session(data: dict):
    conn = get_db()
    if not conn:
        return {"status": "error", "error": "Database not connected"}
    try:
        cur = conn.cursor()
        cur.execute("UPDATE livesession SET status='stopped' WHERE id=%s", (data.get("session_id", ""),))
        conn.commit()
        cur.close()
        conn.close()
        return {"status": "success", "message": "会话已停止"}
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.get("/api/live/equity/{session_id}")
def get_live_equity(session_id: str):
    conn = get_db()
    if not conn:
        return {"equity": []}
    try:
        cur = conn.cursor()
        cur.execute("SELECT timestamp, equity FROM liveequitysnapshot WHERE session_id=%s ORDER BY timestamp DESC LIMIT 100", (session_id,))
        equity = [{"time": r[0], "value": r[1]} for r in cur.fetchall()]
        cur.close()
        conn.close()
        return {"equity": equity}
    except:
        return {"equity": []}

@app.get("/api/live/orders/{session_id}")
def get_live_orders(session_id: str):
    conn = get_db()
    if not conn:
        return {"orders": []}
    try:
        cur = conn.cursor()
        cur.execute("SELECT id, symbol, side, qty, price, status, created_at FROM orders WHERE session_id=%s ORDER BY created_at DESC LIMIT 50", (session_id,))
        orders = []
        for r in cur.fetchall():
            orders.append({"id": str(r[0]), "symbol": r[1], "side": r[2], "qty": r[3], "price": r[4], "status": r[5], "created_at": str(r[6])})
        cur.close()
        conn.close()
        return {"orders": orders}
    except:
        return {"orders": []}

@app.get("/")
@app.get("/app")
def root():
    try:
        with open(f"{JESSE_PATH}/frontend.html", "r", encoding="utf-8") as f:
            html = f.read()
        return HTMLResponse(content=html)
    except:
        return HTMLResponse(content="<h1>Error: frontend.html not found</h1>")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)