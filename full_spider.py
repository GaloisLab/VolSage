import os
import requests
import pandas as pd
import time
from datetime import datetime, timezone

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--symbol")
parser.add_argument("--interval", default="15m")
args = parser.parse_args()

symbol = args.symbol

symbol = symbol.upper()
interval = args.interval
limit = 1000
os.makedirs("./datas", exist_ok=True)
out_csv = f"./datas/{symbol.lower()}_{interval}_full.csv"

# 代理
proxies = {
}

start_date_str = "1997-01-01 00:00:00"   # 首次起始时间（仅在没有历史CSV时生效）
end_date_str   = "2025-10-31 23:59:59"   # None 表示抓到当前UTC时间

def to_ms(dt_str):
    dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)

def now_ms():
    return int(datetime.now(timezone.utc).timestamp() * 1000)

def fetch_klines(symbol, interval, limit, startTime=None, endTime=None):
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if startTime is not None: params["startTime"] = startTime
    if endTime is not None: params["endTime"] = endTime
    r = requests.get(url, params=params, timeout=15, proxies=proxies)
    r.raise_for_status()
    return r.json()

def get_last_row_times(csv_path):
    """
    返回 (last_open_time_ms, last_close_time_ms)；若无文件或空则返回 (None, None)
    为稳妥，读取文件末尾若干行寻找最后一条有效记录。
    """
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return None, None

    # 用 pandas 读末尾 200 行（足够找到最后一条非空）
    try:
        df_tail = pd.read_csv(csv_path, parse_dates=["open_time", "close_time"])
        if df_tail.empty:
            return None, None
        last = df_tail.iloc[-1]
        last_open  = int(last["open_time"])
        last_close = int(last["close_time"])
        return last_open, last_close
    except Exception:
        # 回退：逐行读最后一行
        with open(csv_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            buf = b""
            while pos > 0:
                step = min(4096, pos)
                pos -= step
                f.seek(pos)
                buf = f.read(step) + buf
                if b"\n" in buf:
                    lines = buf.splitlines()
                    for line in reversed(lines):
                        try:
                            parts = line.decode("utf-8-sig").split(",")
                            pass
                        except:
                            continue
                    break
        return None, None

def build_chunk_df(data):
    columns = [
        "open_time","open","high","low","close","volume",
        "close_time","quote_asset_volume","n_trades",
        "taker_buy_base","taker_buy_quote","ignore"
    ]
    df = pd.DataFrame(data, columns=columns)
    # 时间列转UTC时间
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    # 数值列转 float
    numeric_cols = ["open","high","low","close","volume","quote_asset_volume","taker_buy_base","taker_buy_quote"]
    df[numeric_cols] = df[numeric_cols].astype(float)
    # 批内去重 + 排序
    df.drop_duplicates(subset=["open_time"], keep="last", inplace=True)
    df.sort_values("open_time", inplace=True)
    return df

# 计算抓取区间
start_ms = to_ms(start_date_str)
end_ms = to_ms(end_date_str) if end_date_str else now_ms()

# 若存在历史CSV，自动断点续抓
last_open_ms, last_close_ms = get_last_row_times(out_csv)
if last_close_ms is not None:
    cursor = max(last_close_ms + 1, start_ms)   # 继续从文件最后一根K线之后开始
    header_needed = False
    print(f"检测到历史CSV,断点续抓从 {datetime.fromtimestamp(cursor/1000, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} (UTC) 开始 …")
else:
    cursor = start_ms
    header_needed = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
    print(f"从 {start_date_str} (UTC) 开始全量抓取 …")

request_count = 0

while True:
    data = fetch_klines(symbol, interval, limit, startTime=cursor, endTime=end_ms)
    request_count += 1

    if not data:
        print("没有更多数据，抓取完成。")
        break

    df = build_chunk_df(data)

    # 若是断点续抓，额外过滤掉 <= 文件最后一条 open_time 的记录（多重保险）
    if last_open_ms is not None:
        before_len = len(df)
        df = df[df["open_time"] > last_open_ms]
        if len(df) < before_len:
            print(f"过滤重叠记录 {before_len - len(df)} 行（避免重复写入）")

    if df.empty:
        # 虽然API有返回，但都被过滤掉了；推进游标避免卡住
        last_close_time = data[-1][6]  # 仍沿用原脚本用 close_time 推进游标:contentReference[oaicite:1]{index=1}
        cursor = last_close_time + 1
        if request_count % 5 == 0:
            print(f"已请求 {request_count} 次（本批无新增）")
        time.sleep(1)
        # 更新 last_open_ms 以反映推进（不严格需要）
        last_open_ms = last_open_ms
        continue

    # 写入CSV（边抓边写）
    df.to_csv(
        out_csv,
        mode='a',
        index=False,
        encoding="utf-8-sig",
        header=header_needed
    )
    header_needed = False
    print(f"已请求 {request_count} 次，本批写入 {len(df)} 行 -> {out_csv}")

    # 更新断点参照：以本批最后一行作为“已写入”的末尾
    last_row = df.iloc[-1]
    last_open_ms = int(last_row["open_time"])
    last_close_time = int(last_row["close_time"])

    # 推进游标（使用 close_time + 1ms）
    next_cursor = last_close_time + 1
    if next_cursor <= cursor:
        print("游标未推进，终止以避免死循环。")
        break
    cursor = next_cursor

    # 轻微限速，避免触发频控
    time.sleep(1)

print("全部抓取完成。")
