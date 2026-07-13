import argparse
import json
import math
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests
import torch

from volatility import BASE_FEATURE_COLS, EPS, TransformerRegressor, WINDOW


FUTURES_BASE_URL = "https://fapi.binance.com"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "n_trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def interval_to_minutes(interval: str) -> int:
    unit = interval[-1]
    value = int(interval[:-1])
    if unit == "m":
        return value
    if unit == "h":
        return value * 60
    if unit == "d":
        return value * 1440
    if unit == "w":
        return value * 10080
    raise ValueError(f"Unsupported interval: {interval}")


def fetch_futures_klines(symbol: str, interval: str, limit: int, base_url: str, proxies=None) -> pd.DataFrame:
    url = f"{base_url.rstrip('/')}/fapi/v1/klines"
    params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=15, proxies=proxies)
    resp.raise_for_status()
    data = resp.json()
    if not data:
        raise RuntimeError(f"No kline data returned for {symbol} {interval}")

    df = pd.DataFrame(data, columns=KLINE_COLUMNS)
    for col in KLINE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    df = df[df["close_time"] <= now_ms]
    if df.empty:
        raise RuntimeError(f"No closed kline available for {symbol} {interval}")
    return df.reset_index(drop=True)


def build_feature_frame_from_df(df: pd.DataFrame, prefix: str = ""):
    df = df.copy()
    df = df.sort_values("close_time").drop_duplicates("close_time", keep="last")

    close = df["close"].astype(float).values
    lr = np.zeros_like(close, dtype=np.float64)
    lr[1:] = np.log((close[1:] + EPS) / (close[:-1] + EPS))
    df["log_return"] = lr

    ema20 = df["close"].ewm(span=20, adjust=False, min_periods=5).mean()
    ema60 = df["close"].ewm(span=60, adjust=False, min_periods=10).mean()
    df["ema_diff"] = (ema20 - ema60) / (ema60.abs() + EPS)
    df["vol_roll"] = df["log_return"].rolling(60, min_periods=10).std()

    O = df["open"].astype(float).values
    H = df["high"].astype(float).values
    L = df["low"].astype(float).values
    log_hl = np.log((H + EPS) / (L + EPS))
    log_co = np.log((close + EPS) / (O + EPS))
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
    df["gk_var"] = np.maximum(gk_var, 1e-9)

    df["gk_roc"] = df["gk_var"] / (df["gk_var"].shift(1) + EPS)
    gk_ma5 = df["gk_var"].rolling(5).mean()
    df["gk_trend"] = (df["gk_var"] - gk_ma5) / (gk_ma5 + EPS)
    df["gk_volatility"] = df["gk_var"].rolling(10).std()

    df["rel_open"] = (df["open"] - df["close"]) / (df["close"].abs() + EPS)
    df["rel_high"] = (df["high"] - df["close"]) / (df["close"].abs() + EPS)
    df["rel_low"] = (df["low"] - df["close"]) / (df["close"].abs() + EPS)
    df["bar_range"] = (df["high"] - df["low"]) / (df["close"].abs() + EPS)
    bar_mid = (df["high"] + df["low"]) / 2
    df["body_pos"] = (df["close"] - bar_mid) / (df["bar_range"].abs() + EPS)

    for col in ["gk_var", "volume", "bar_range", "vol_roll", "gk_roc", "gk_trend", "gk_volatility"]:
        df[f"{col}_smooth"] = df[col].rolling(5, min_periods=1).mean()

    out_cols = ["close_time", "close", "gk_var"] + BASE_FEATURE_COLS
    out = df[out_cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    feature_cols = list(BASE_FEATURE_COLS)
    if prefix:
        rename_map = {c: f"{prefix}_{c}" for c in feature_cols}
        out = out.rename(columns=rename_map)
        feature_cols = [rename_map[c] for c in feature_cols]

    return out, feature_cols


def build_live_features(symbol: str, interval: str, aux_intervals, limit: int, base_url: str, proxies=None):
    base_raw = fetch_futures_klines(symbol, interval, limit, base_url, proxies)
    base_df, feature_cols = build_feature_frame_from_df(base_raw)
    base_df = base_df.sort_values("close_time").reset_index(drop=True)

    for aux_interval in aux_intervals:
        aux_raw = fetch_futures_klines(symbol, aux_interval, limit, base_url, proxies)
        aux_df, aux_feature_cols = build_feature_frame_from_df(aux_raw, prefix=f"tf_{aux_interval}")
        aux_df = aux_df.drop(columns=["close", "gk_var"]).sort_values("close_time")
        base_df = pd.merge_asof(
            base_df.sort_values("close_time"),
            aux_df,
            on="close_time",
            direction="backward",
        )
        feature_cols.extend(aux_feature_cols)

    base_df = base_df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    if len(base_df) < WINDOW:
        raise RuntimeError(f"Not enough feature rows after cleanup: {len(base_df)} < WINDOW {WINDOW}")

    return base_df, feature_cols


def load_model(checkpoint_path: str, scaler_path: str, device):
    scaler = joblib.load(scaler_path)
    state = torch.load(checkpoint_path, map_location=device)
    input_size = state["input_proj.weight"].shape[1]

    if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != input_size:
        raise RuntimeError(
            f"Scaler feature count ({scaler.n_features_in_}) does not match model input size ({input_size}). "
            "Use the scaler saved from the same training run as the checkpoint."
        )

    model = TransformerRegressor(
        input_size=input_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.2,
        pooling="attn",
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, scaler, input_size


@torch.no_grad()
def predict_once(args, model, scaler, input_size, device):
    proxies = None
    if args.proxy:
        proxies = {"http": args.proxy, "https": args.proxy}

    live_df, feature_cols = build_live_features(
        symbol=args.symbol,
        interval=args.interval,
        aux_intervals=args.aux_interval,
        limit=args.limit,
        base_url=args.base_url,
        proxies=proxies,
    )

    if len(feature_cols) != input_size:
        raise RuntimeError(
            f"Live feature count ({len(feature_cols)}) does not match model input size ({input_size}). "
            "If the model was trained without auxiliary timeframes, do not pass --aux-interval. "
            "If it was trained with auxiliary timeframes, pass the same ones in the same order."
        )

    features = live_df[feature_cols].values.astype(np.float32)
    features = scaler.transform(features).astype(np.float32)
    x = torch.from_numpy(features[-WINDOW:]).unsqueeze(0).to(device)

    pred_log_var = model(x).view(-1).item()
    pred_var = float(math.exp(pred_log_var))
    pred_vol = float(math.sqrt(pred_var))
    horizon_vol = float(math.sqrt(pred_var * args.horizon_bars))
    annualized_vol = float(math.sqrt(pred_var * (365 * 24 * 60 / interval_to_minutes(args.interval))))

    last = live_df.iloc[-1]
    close_time = datetime.fromtimestamp(int(last["close_time"]) / 1000, tz=timezone.utc)
    result = {
        "symbol": args.symbol.upper(),
        "interval": args.interval,
        "close_time_utc": close_time.strftime("%Y-%m-%d %H:%M:%S"),
        "last_close": float(last["close"]),
        "pred_log_variance": pred_log_var,
        "pred_variance_per_bar": pred_var,
        "pred_volatility_per_bar": pred_vol,
        "pred_volatility_per_bar_pct": pred_vol * 100,
        "pred_horizon_bars": args.horizon_bars,
        "pred_horizon_volatility": horizon_vol,
        "pred_horizon_volatility_pct": horizon_vol * 100,
        "pred_annualized_volatility": annualized_vol,
        "pred_annualized_volatility_pct": annualized_vol * 100,
        "feature_count": len(feature_cols),
    }
    return result


def print_result(result):
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Realtime volatility inference from Binance USD-M futures klines.")
    parser.add_argument("--symbol", default="CELOUSDT")
    parser.add_argument("--interval", default="15m")
    parser.add_argument("--aux-interval", action="append", default=[], help="Auxiliary timeframe, e.g. 5m or 1h.")
    parser.add_argument("--checkpoint", default="volatility/checkpoints/best.pt")
    parser.add_argument("--scaler", default="volatility/configs/scaler.joblib")
    parser.add_argument("--base-url", default=FUTURES_BASE_URL)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--horizon-bars", type=int, default=8)
    parser.add_argument("--sleep", type=int, default=60)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--proxy", default=None, help="Optional proxy, e.g. http://127.0.0.1:7890")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, scaler, input_size = load_model(args.checkpoint, args.scaler, device)

    while True:
        result = predict_once(args, model, scaler, input_size, device)
        print_result(result)
        if not args.loop:
            break
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
