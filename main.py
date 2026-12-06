import html
import os
import re
import sys
import time
import numpy as np
import pandas as pd
import requests
import ta
from google import genai

# ==================== 1. CẤU HÌNH BIẾN MÔI TRƯỜNG ====================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

SYMBOL = os.getenv("SYMBOL", "BTC-USDT")
INTERVAL = os.getenv("INTERVAL", "1h")

# ==================== 2. THAM SỐ CHIẾN LƯỢC TRADINGVIEW ====================
MFI_LENGTH = 14
HMA_SMOOTHING = 14
ATR_LENGTH = 14
PIVOT_LEFT = 10
PIVOT_RIGHT = 4
MAX_PIVOT_DIST = 60
MIN_PIVOT_DIST = 5

WAIT_HOURS = 3              # Số nến giữ hiệu lực tín hiệu sau khi xác nhận pivot
MAX_PULLBACK_PCT = 0.035    # 3.5%
ATR_MULT = 3.0              # 3x ATR
RR_RATIO = 2.0
SL_BUFFER = 0.002           # 0.2%

GEMINI_MODELS = ("gemini-2.5-flash", "gemini-2.0-flash")


# ==================== 3. CÁC HÀM TÍNH TOÁN KỸ THUẬT ====================
def _interval_to_ms(interval: str) -> int | None:
    """Chuyển chuỗi khung thời gian (vd: '1h', '15m', '1d') sang mili-giây."""
    match = re.fullmatch(r"(\d+)([mhdwM])", interval.strip())
    if not match:
        return None
    value = int(match.group(1))
    unit = match.group(2)
    unit_ms = {
        "m": 60_000,
        "h": 3_600_000,
        "d": 86_400_000,
        "w": 604_800_000,
        "M": 2_592_000_000,
    }.get(unit)
    return value * unit_ms if unit_ms else None


def calc_wma(series: pd.Series, length: int) -> pd.Series:
    """Tính Weighted Moving Average (WMA) chuẩn Pine Script (vectorized)."""
    if length <= 1:
        return series.astype(float)

    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    if len(values) < length:
        return pd.Series(out, index=series.index)

    weights = np.arange(1, length + 1, dtype=float)
    windows = np.lib.stride_tricks.sliding_window_view(values, length)
    out[length - 1:] = (windows @ weights) / weights.sum()
    return pd.Series(out, index=series.index)


def calc_hma(series: pd.Series, length: int) -> pd.Series:
    """Tính Hull Moving Average (HMA) chuẩn Pine Script (math.round)."""
    half_length = max(1, int(round(length / 2)))
    sqrt_length = max(1, int(round(np.sqrt(length))))
    wma_half = calc_wma(series, half_length)
    wma_full = calc_wma(series, length)
    diff = 2.0 * wma_half - wma_full
    return calc_wma(diff, sqrt_length)


def pine_mfi(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Tính Money Flow Index theo chuẩn TradingView (ta.mfi(hlc3, length))."""
    hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
    raw_flow = hlc3 * df["volume"]
    delta = hlc3.diff()

    # Giữ NaN ở bar đầu tiên (delta chưa xác định) để không tính thiếu 1 kỳ ở đầu chuỗi
    pos_flow = pd.Series(np.where(delta > 0, raw_flow, 0.0), index=df.index).where(delta.notna())
    neg_flow = pd.Series(np.where(delta < 0, raw_flow, 0.0), index=df.index).where(delta.notna())

    pos_sum = pos_flow.rolling(window=length, min_periods=length).sum()
    neg_sum = neg_flow.rolling(window=length, min_periods=length).sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        mfi_vals = np.where(
            neg_sum == 0,
            np.where(pos_sum == 0, 50.0, 100.0),
            100.0 - (100.0 / (1.0 + (pos_sum / neg_sum))),
        )
    return pd.Series(mfi_vals, index=df.index).where(pos_sum.notna() & neg_sum.notna())


def get_bingx_klines(symbol: str = "BTC-USDT", interval: str = "1h", limit: int = 250) -> pd.DataFrame:
    """Lấy dữ liệu nến Perpetual Swap đã đóng từ BingX."""
    url = "https://open-api.bingx.com/openApi/swap/v3/quote/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if data.get("code") != 0 or not data.get("data"):
        raise ValueError(f"Lỗi lấy dữ liệu {symbol} từ BingX: {data}")

    df = pd.DataFrame(data["data"])
    rename_map = {}
    for col in df.columns:
        c_low = col.lower()
        if "time" in c_low:
            rename_map[col] = "timestamp"
        elif "open" in c_low:
            rename_map[col] = "open"
        elif "high" in c_low:
            rename_map[col] = "high"
        elif "low" in c_low:
            rename_map[col] = "low"
        elif "close" in c_low:
            rename_map[col] = "close"
        elif "vol" in c_low:
            rename_map[col] = "volume"

    df = df.rename(columns=rename_map)
    required_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dữ liệu BingX thiếu cột bắt buộc: {missing_cols}")

    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="raise")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)

    df = df.sort_values("timestamp").drop_duplicates(subset="timestamp", keep="last").reset_index(drop=True)

    # Loại bỏ nến đang chạy (chưa đóng) để tránh repaint MFI/HMA/Pivot so với TradingView
    interval_ms = _interval_to_ms(interval)
    if interval_ms and not df.empty:
        now_ms = int(time.time() * 1000)
        df = df[df["timestamp"] + interval_ms <= now_ms].reset_index(drop=True)

    min_bars = MFI_LENGTH + HMA_SMOOTHING + PIVOT_LEFT + PIVOT_RIGHT + 2
    if len(df) < min_bars:
        raise ValueError(f"Không đủ nến đã đóng để phân tích ({len(df)} < {min_bars}).")

    return df


def _is_pivot(values: np.ndarray, idx: int, left: int, right: int, mode: str) -> bool:
    """Kiểm tra Pivot High/Low tại idx (khớp tie-break bên phải của TradingView)."""
    left_slice = values[idx - left : idx]
    right_slice = values[idx + 1 : idx + right + 1]
    pivot_val = values[idx]
    if mode == "high":
        return bool(np.all(left_slice <= pivot_val) and np.all(right_slice < pivot_val))
    if mode == "low":
        return bool(np.all(left_slice >= pivot_val) and np.all(right_slice > pivot_val))
    raise ValueError(f"Mode pivot không hợp lệ: {mode}")


def _build_divergence_signal(
    side: str,
    bar_idx: int,
    curr_price: float,
    curr_atr: float,
    last_pivot_price: float,
    prev_pivot_price: float,
    last_pivot_mfi: float,
    prev_pivot_mfi: float,
    last_pivot_bar: int,
    prev_pivot_bar: int,
    timestamp_ms: int,
) -> dict | None:
    """Kiểm tra điều kiện phân kỳ thường và tạo setup Entry/SL/TP hợp lệ."""
    if not (np.isfinite(last_pivot_mfi) and np.isfinite(prev_pivot_mfi)):
        return None
    if not (np.isfinite(curr_atr) and curr_atr > 0):
        return None

    dist = last_pivot_bar - prev_pivot_bar
    if not (MIN_PIVOT_DIST <= dist <= MAX_PIVOT_DIST):
        return None

    if side == "LONG":
        if not (last_pivot_price < prev_pivot_price and last_pivot_mfi > prev_pivot_mfi):
            return None
        sl = round(last_pivot_price * (1.0 - SL_BUFFER), 2)
        if curr_price <= sl:
            return None
        tp = round(curr_price + (curr_price - sl) * RR_RATIO, 2)
    elif side == "SHORT":
        if not (last_pivot_price > prev_pivot_price and last_pivot_mfi < prev_pivot_mfi):
            return None
        sl = round(last_pivot_price * (1.0 + SL_BUFFER), 2)
        if curr_price >= sl:
            return None
        tp = round(curr_price - (sl - curr_price) * RR_RATIO, 2)
    else:
        return None

    pullback_pct = abs(curr_price - last_pivot_price) / last_pivot_price
    atr_distance = abs(curr_price - last_pivot_price)
    if pullback_pct > MAX_PULLBACK_PCT or atr_distance > (ATR_MULT * curr_atr):
        return None

    return {
        "bar": bar_idx,
        "type": side,
        "price": round(curr_price, 2),
        "sl": sl,
        "tp": tp,
        "pivot_price": round(last_pivot_price, 2),
        "timestamp": int(timestamp_ms),
    }


def _is_signal_still_active(
    sig: dict,
    highs: np.ndarray,
    lows: np.ndarray,
    last_bar_idx: int,
) -> bool:
    """Kiểm tra tín hiệu trong vùng WAIT_HOURS chưa chạm SL hoặc TP ở các nến sau đó."""
    sig_bar = sig["bar"]
    if (last_bar_idx - sig_bar) > WAIT_HOURS:
        return False

    for k in range(sig_bar + 1, last_bar_idx + 1):
        if sig["type"] == "LONG":
            if lows[k] <= sig["sl"] or highs[k] >= sig["tp"]:
                return False
        else:
            if highs[k] >= sig["sl"] or lows[k] <= sig["tp"]:
                return False
    return True


def _classify_mfi_zone(mfi_val: float) -> str:
    """Phân vùng động lượng MFI."""
    if mfi_val >= 80:
        return "Quá mua"
    if mfi_val > 60:
        return "Tích cực"
    if mfi_val >= 40:
        return "Trung lập"
    if mfi_val > 20:
        return "Suy yếu"
    return "Quá bán"


def _calc_price_change_pct(timestamps: np.ndarray, closes: np.ndarray, hours: int) -> float | None:
    """Tính phần trăm thay đổi giá đóng cửa trong `hours` giờ gần nhất."""
    if len(timestamps) < 2:
        return None
    target_ts = int(timestamps[-1]) - hours * 3_600_000
    diffs = np.abs(timestamps[:-1] - target_ts)
    idx = int(np.argmin(diffs))
    if diffs[idx] > 3_600_000:
        return None
    ref_price = float(closes[idx])
    if ref_price <= 0:
        return None
    return round(((float(closes[-1]) - ref_price) / ref_price) * 100.0, 2)


def calculate_strategy(df: pd.DataFrame) -> dict:
    """Tái hiện chiến lược HMA-MFI Divergence chuẩn TradingView trên nến đã đóng."""
    df = df.copy()
    df["mfi_raw"] = pine_mfi(df, length=MFI_LENGTH)
    df["mfi_hma"] = calc_hma(df["mfi_raw"], length=HMA_SMOOTHING)
    df["atr"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=ATR_LENGTH)

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    mfis = df["mfi_hma"].to_numpy(dtype=float)
    atrs = df["atr"].to_numpy(dtype=float)
    timestamps = df["timestamp"].to_numpy(dtype=np.int64)
    n = len(df)

    last_ph_price = prev_ph_price = None
    last_ph_bar = prev_ph_bar = None
    last_mfi_ph = prev_mfi_ph = np.nan

    last_pl_price = prev_pl_price = None
    last_pl_bar = prev_pl_bar = None
    last_mfi_pl = prev_mfi_pl = np.nan

    signals = []

    for i in range(PIVOT_LEFT + PIVOT_RIGHT, n):
        p_idx = i - PIVOT_RIGHT
        curr_price = closes[i]
        curr_atr = atrs[i]

        if _is_pivot(highs, p_idx, PIVOT_LEFT, PIVOT_RIGHT, "high"):
            prev_ph_price, prev_ph_bar, prev_mfi_ph = last_ph_price, last_ph_bar, last_mfi_ph
            last_ph_price, last_ph_bar, last_mfi_ph = highs[p_idx], p_idx, mfis[p_idx]

            if prev_ph_bar is not None and prev_ph_price is not None:
                sig = _build_divergence_signal(
                    side="SHORT",
                    bar_idx=i,
                    curr_price=curr_price,
                    curr_atr=curr_atr,
                    last_pivot_price=last_ph_price,
                    prev_pivot_price=prev_ph_price,
                    last_pivot_mfi=last_mfi_ph,
                    prev_pivot_mfi=prev_mfi_ph,
                    last_pivot_bar=last_ph_bar,
                    prev_pivot_bar=prev_ph_bar,
                    timestamp_ms=timestamps[i],
                )
                if sig is not None:
                    signals.append(sig)

        if _is_pivot(lows, p_idx, PIVOT_LEFT, PIVOT_RIGHT, "low"):
            prev_pl_price, prev_pl_bar, prev_mfi_pl = last_pl_price, last_pl_bar, last_mfi_pl
            last_pl_price, last_pl_bar, last_mfi_pl = lows[p_idx], p_idx, mfis[p_idx]

            if prev_pl_bar is not None and prev_pl_price is not None:
                sig = _build_divergence_signal(
                    side="LONG",
                    bar_idx=i,
                    curr_price=curr_price,
                    curr_atr=curr_atr,
                    last_pivot_price=last_pl_price,
                    prev_pivot_price=prev_pl_price,
                    last_pivot_mfi=last_mfi_pl,
                    prev_pivot_mfi=prev_mfi_pl,
                    last_pivot_bar=last_pl_bar,
                    prev_pivot_bar=prev_pl_bar,
                    timestamp_ms=timestamps[i],
                )
                if sig is not None:
                    signals.append(sig)

    latest_signal = "NONE"
    setup = None
    last_bar_idx = n - 1
    if signals:
        last_sig = signals[-1]
        if _is_signal_still_active(last_sig, highs, lows, last_bar_idx):
            latest_signal = last_sig["type"]
            setup = {**last_sig, "bars_ago": last_bar_idx - last_sig["bar"]}

    raw_last_mfi = mfis[-1]
    current_mfi_val = round(float(raw_last_mfi), 1) if np.isfinite(raw_last_mfi) else 50.0
    curr_close = closes[-1]

    return {
        "current_price": round(float(curr_close), 1),
        "change_4h_pct": _calc_price_change_pct(timestamps, closes, 4),
        "change_24h_pct": _calc_price_change_pct(timestamps, closes, 24),
        "current_mfi": current_mfi_val,
        "mfi_zone": _classify_mfi_zone(current_mfi_val),
        "signal": latest_signal,
        "setup": setup,
        "resistance": round(float(last_ph_price), 1) if last_ph_price is not None else round(float(df["high"].tail(20).max()), 1),
        "support": round(float(last_pl_price), 1) if last_pl_price is not None else round(float(df["low"].tail(20).min()), 1),
    }


# ==================== 4. GỌI GEMINI AI & GỬI TELEGRAM ====================
def _format_pct_change(pct: float | None) -> str:
    """Định dạng phần trăm biến động giá kèm emoji trực quan."""
    if pct is None:
        return "N/A"
    if pct > 0:
        return f"🟢 +{pct:.2f}%"
    if pct < 0:
        return f"🔴 {pct:.2f}%"
    return "⚪ 0.00%"


def _generate_quick_action(pair_name: str, tf: str, data: dict, signal_text: str) -> str:
    """Nhờ Gemini viết đúng 1 câu gợi ý hành động; fallback xác định nếu API lỗi."""
    setup = data["setup"]
    if data["signal"] == "NONE" or not setup:
        fallback_action = (
            f"Chờ giá phản ứng tại hỗ trợ {data['support']} hoặc kháng cự {data['resistance']}."
        )
    else:
        fallback_action = (
            f"Theo dõi {data['signal']}: Entry {setup['price']}, SL {setup['sl']}, TP {setup['tp']}."
        )

    prompt = f"""
Viết ĐÚNG 1 câu tiếng Việt ngắn gọn (tối đa 25 từ) gợi ý hành động giao dịch từ dữ liệu sau.
Không dùng markdown, không dấu sao (*), không thẻ HTML, không mở đầu hay giải thích thêm.
- Cặp: {pair_name} | Khung: {tf}
- Giá đóng nến gần nhất: {data['current_price']}
- Biến động giá: 4h ({data['change_4h_pct']}%) | 24h ({data['change_24h_pct']}%)
- MFI(14)-HMA: {data['current_mfi']} ({data['mfi_zone']})
- Tín hiệu: {signal_text}
- Kháng cự: {data['resistance']} | Hỗ trợ: {data['support']}
- Setup (nếu có): {setup}
"""

    client = genai.Client(api_key=GEMINI_API_KEY)
    for model_name in GEMINI_MODELS:
        for _ in range(3):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                text = (resp.text or "").replace("*", "").strip()
                if text:
                    return text.splitlines()[0].strip()
                break
            except Exception as e:
                err_msg = str(e)
                if "503" in err_msg or "429" in err_msg or "UNAVAILABLE" in err_msg:
                    time.sleep(3)
                else:
                    break

    return fallback_action


def ask_ai_agent(symbol: str, tf: str, data: dict) -> str:
    """Tạo báo cáo HTML cố định số liệu và ghép câu hành động từ Gemini."""
    pair_name = symbol.replace("-", "/")

    if data["signal"] == "LONG":
        signal_text = "PHÂN KỲ TĂNG (BULLISH DIVERGENCE)"
    elif data["signal"] == "SHORT":
        signal_text = "PHÂN KỲ GIẢM (BEARISH DIVERGENCE)"
    else:
        signal_text = "KHÔNG CÓ TÍN HIỆU"

    action_text = html.escape(_generate_quick_action(pair_name, tf, data, signal_text))
    setup = data["setup"]

    setup_block = ""
    if setup:
        age_text = "nến vừa đóng" if setup["bars_ago"] == 0 else f"{setup['bars_ago']} nến trước"
        setup_block = (
            f"\n• <b>Setup ({age_text}):</b> Entry {setup['price']} | "
            f"SL {setup['sl']} | TP {setup['tp']}"
        )

    chg_4h_text = _format_pct_change(data["change_4h_pct"])
    chg_24h_text = _format_pct_change(data["change_24h_pct"])

    return (
        f"⚡ <b>{html.escape(pair_name)}</b> | Khung <b>{html.escape(tf)}</b>\n"
        f"• <b>Giá đóng nến:</b> {data['current_price']}\n"
        f"• <b>Biến động:</b> 4h: {chg_4h_text} | 24h: {chg_24h_text}\n"
        f"• <b>MFI(14):</b> {data['current_mfi']} ({html.escape(data['mfi_zone'])})\n"
        f"• <b>Tín hiệu:</b> {html.escape(signal_text)}"
        f"{setup_block}\n\n"
        f"📊 <b>Mốc kỹ thuật:</b>\n"
        f"• <b>Kháng cự:</b> {data['resistance']}\n"
        f"• <b>Hỗ trợ:</b> {data['support']}\n\n"
        f"🎯 <b>Hành động nhanh:</b> {action_text}"
    )


def _sanitize_secret(text: str) -> str:
    """Ẩn Bot Token khỏi thông báo lỗi nếu xuất hiện trong URL của exception."""
    if TELEGRAM_BOT_TOKEN:
        return text.replace(TELEGRAM_BOT_TOKEN, "***")
    return text


def send_telegram_alert(message: str) -> None:
    """Gửi tin nhắn HTML về Telegram, fallback plain text nếu lỗi parse HTML."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message.strip(), "parse_mode": "HTML"}
    resp = requests.post(url, json=payload, timeout=10)
    if resp.ok:
        return

    plain_text = re.sub(r"<[^>]*>", "", message).strip()
    fallback_resp = requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": plain_text},
        timeout=10,
    )
    fallback_resp.raise_for_status()


def main() -> None:
    if not GEMINI_API_KEY or not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Lỗi: Thiếu Secrets cấu hình!")
        sys.exit(1)

    print(f"--- Đang quét và phân tích {SYMBOL} ({INTERVAL}) ---")
    try:
        df = get_bingx_klines(SYMBOL, interval=INTERVAL, limit=250)
        data = calculate_strategy(df)
        message = ask_ai_agent(SYMBOL, INTERVAL, data)
        send_telegram_alert(message)
        print(f"Đã gửi báo cáo {SYMBOL} thành công về Telegram!")
    except Exception as e:
        safe_err = _sanitize_secret(str(e))
        print(f"Lỗi khi xử lý {SYMBOL}: {safe_err}")
        try:
            send_telegram_alert(f"⚠️ Lỗi quét {html.escape(SYMBOL)}: {html.escape(safe_err)}")
        except Exception as tg_err:
            print(f"Không gửi được cảnh báo lỗi về Telegram: {_sanitize_secret(str(tg_err))}")
        sys.exit(1)


if __name__ == "__main__":
    main()
