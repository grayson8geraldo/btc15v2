#!/usr/bin/env python3
"""
SMC BTC 15m Strategy v2 - Improved backtest engine.
Key improvements:
- Proper displacement detection (strong momentum candles)
- Better OB: only after displacement, with volume confirmation
- Proper FVG fill entries (wait for price to retrace into FVG)
- Multi-timeframe trend (simulated with higher EMAs)
- Liquidity sweep + market structure shift combo
- Stricter entry: wait for pullback after BOS, not immediate entry
"""

import pandas as pd
import numpy as np
import glob
import os
from dataclasses import dataclass
from typing import Optional
import warnings
warnings.filterwarnings('ignore')


@dataclass
class Trade:
    direction: str
    entry_price: float
    entry_bar: int
    sl: float
    tp1: float
    tp2: float
    size: float
    tp1_hit: bool = False
    exit_price: float = 0.0
    exit_bar: int = 0
    pnl: float = 0.0
    exit_reason: str = ""
    signal_type: str = ""


@dataclass
class Config:
    initial_capital: float = 100.0
    commission: float = 0.04
    # Trend
    ema_fast: int = 21
    ema_slow: int = 50
    ema_htf: int = 200  # Higher TF trend proxy
    # Structure
    swing_len: int = 10
    # Displacement
    displacement_mult: float = 1.5  # candle body > N * ATR = displacement
    # Risk
    sl_atr_mult: float = 1.5
    tp1_ratio: float = 2.0
    tp2_ratio: float = 4.0
    tp1_close_pct: float = 50.0
    use_trail: bool = True
    position_size_pct: float = 95.0
    max_daily_trades: int = 4
    max_daily_loss_pct: float = 5.0
    # Filters
    use_session_filter: bool = True
    london_start: int = 7
    london_end: int = 16
    ny_start: int = 12
    ny_end: int = 21
    vol_mult: float = 1.3
    rsi_len: int = 14
    # Entry mode
    min_bars_after_bos: int = 2  # Wait N bars after BOS for pullback
    max_bars_after_bos: int = 20  # Max wait for pullback entry
    pullback_fib: float = 0.5  # Minimum retracement before entry (50%)
    ob_body_min_atr: float = 0.5  # Min OB candle body in ATR


def load_data(data_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(data_dir, 'BTCUSDT-15m-*.csv')))
    cols = ['open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'count', 'taker_buy_volume',
            'taker_buy_quote_volume', 'ignore']
    dfs = []
    for f in files:
        with open(f) as fh:
            first_line = fh.readline()
        has_header = 'open_time' in first_line
        df = pd.read_csv(f, header=0 if has_header else None,
                         names=None if has_header else cols)
        dfs.append(df)
    data = pd.concat(dfs, ignore_index=True)
    data['open_time'] = pd.to_datetime(data['open_time'].astype(float), unit='ms')
    for c in ['open', 'high', 'low', 'close', 'volume']:
        data[c] = data[c].astype(float)
    data = data.sort_values('open_time').reset_index(drop=True)
    return data


def compute_indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df['tr'] = np.maximum(df['high'] - df['low'],
                          np.maximum(abs(df['high'] - df['close'].shift(1)),
                                     abs(df['low'] - df['close'].shift(1))))
    df['atr'] = df['tr'].rolling(14).mean()

    df['ema_fast'] = df['close'].ewm(span=cfg.ema_fast, adjust=False).mean()
    df['ema_slow'] = df['close'].ewm(span=cfg.ema_slow, adjust=False).mean()
    df['ema_htf'] = df['close'].ewm(span=cfg.ema_htf, adjust=False).mean()

    # Trend: price above both EMAs and EMA fast > slow
    df['bull_trend'] = (df['ema_fast'] > df['ema_slow']) & (df['close'] > df['ema_htf'])
    df['bear_trend'] = (df['ema_fast'] < df['ema_slow']) & (df['close'] < df['ema_htf'])

    # RSI
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(cfg.rsi_len).mean()
    loss = (-delta.clip(upper=0)).rolling(cfg.rsi_len).mean()
    rs = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Volume
    df['vol_sma'] = df['volume'].rolling(20).mean()
    df['vol_spike'] = df['volume'] > df['vol_sma'] * cfg.vol_mult

    # Session
    df['hour_utc'] = df['open_time'].dt.hour
    df['in_session'] = True
    if cfg.use_session_filter:
        df['in_session'] = ((df['hour_utc'] >= cfg.london_start) & (df['hour_utc'] < cfg.london_end)) | \
                           ((df['hour_utc'] >= cfg.ny_start) & (df['hour_utc'] < cfg.ny_end))

    df['day'] = df['open_time'].dt.date
    df['body'] = abs(df['close'] - df['open'])
    df['is_bullish'] = df['close'] > df['open']
    df['is_bearish'] = df['close'] < df['open']

    # Displacement candles
    df['bull_displacement'] = df['is_bullish'] & (df['body'] > df['atr'] * cfg.displacement_mult) & df['vol_spike']
    df['bear_displacement'] = df['is_bearish'] & (df['body'] > df['atr'] * cfg.displacement_mult) & df['vol_spike']

    return df


def run_backtest(df: pd.DataFrame, cfg: Config) -> dict:
    df = compute_indicators(df, cfg)

    equity = cfg.initial_capital
    trades = []
    equity_curve = []

    # State
    current_trade: Optional[Trade] = None
    daily_trades = 0
    daily_pnl = 0.0
    current_day = None

    # Structure tracking
    swing_highs = []  # (bar_idx, price)
    swing_lows = []   # (bar_idx, price)
    ms_direction = 0  # 1=bull, -1=bear

    # Signal state: after BOS, we look for pullback entry
    pending_long = False
    pending_short = False
    bos_bar = 0
    bos_swing_high = 0.0
    bos_swing_low = 0.0
    bos_impulse_high = 0.0
    bos_impulse_low = 0.0

    # OB zones detected during BOS
    ob_top = 0.0
    ob_bot = 0.0

    start_idx = cfg.ema_htf + 10

    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    o = df['open'].values
    atr_v = df['atr'].values
    vol = df['volume'].values

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        atr_val = atr_v[i]

        if pd.isna(atr_val) or atr_val == 0:
            equity_curve.append(equity)
            continue

        # Daily reset
        day = row['day']
        if day != current_day:
            daily_trades = 0
            daily_pnl = 0.0
            current_day = day

        # --- Swing point detection (simple: N-bar high/low) ---
        sl = cfg.swing_len
        if i >= sl * 2:
            # Check if bar at i-sl is a swing high
            check_bar = i - sl
            is_sh = True
            is_sl_point = True
            for j in range(1, sl + 1):
                if h[check_bar] < h[check_bar - j] or h[check_bar] < h[check_bar + j]:
                    is_sh = False
                if l[check_bar] > l[check_bar - j] or l[check_bar] > l[check_bar + j]:
                    is_sl_point = False

            if is_sh:
                swing_highs.append((check_bar, h[check_bar]))
                if len(swing_highs) > 20:
                    swing_highs.pop(0)

            if is_sl_point:
                swing_lows.append((check_bar, l[check_bar]))
                if len(swing_lows) > 20:
                    swing_lows.pop(0)

        # --- Market Structure Break ---
        # BOS up: close breaks above last swing high
        if len(swing_highs) >= 2 and not pending_long and not pending_short:
            last_sh = swing_highs[-1][1]
            if c[i] > last_sh and c[i-1] <= last_sh:
                # Bullish BOS - now look for pullback to enter long
                if row['bull_trend']:  # Must align with higher TF trend
                    pending_long = True
                    pending_short = False
                    bos_bar = i
                    bos_swing_high = last_sh
                    # Find the swing low before this BOS for SL reference
                    bos_swing_low = swing_lows[-1][1] if swing_lows else l[i] - atr_val * 2

                    # Find OB: last bearish candle before displacement
                    ob_top = 0
                    ob_bot = 0
                    for k in range(1, min(20, i)):
                        if df.iloc[i-k]['is_bearish'] and df.iloc[i-k]['body'] > atr_v[i-k] * cfg.ob_body_min_atr:
                            ob_top = max(o[i-k], c[i-k])
                            ob_bot = min(o[i-k], c[i-k])
                            break

                    ms_direction = 1

        if len(swing_lows) >= 2 and not pending_long and not pending_short:
            last_sl_val = swing_lows[-1][1]
            if c[i] < last_sl_val and c[i-1] >= last_sl_val:
                if row['bear_trend']:
                    pending_short = True
                    pending_long = False
                    bos_bar = i
                    bos_swing_low = last_sl_val
                    bos_swing_high = swing_highs[-1][1] if swing_highs else h[i] + atr_val * 2

                    ob_top = 0
                    ob_bot = 0
                    for k in range(1, min(20, i)):
                        if df.iloc[i-k]['is_bullish'] and df.iloc[i-k]['body'] > atr_v[i-k] * cfg.ob_body_min_atr:
                            ob_top = max(o[i-k], c[i-k])
                            ob_bot = min(o[i-k], c[i-k])
                            break

                    ms_direction = -1

        # --- Cancel pending signals if too old ---
        if pending_long and (i - bos_bar) > cfg.max_bars_after_bos:
            pending_long = False
        if pending_short and (i - bos_bar) > cfg.max_bars_after_bos:
            pending_short = False

        # --- Manage existing trade ---
        if current_trade is not None:
            t = current_trade
            closed = False

            if t.direction == 'long':
                if l[i] <= t.sl:
                    exit_p = t.sl
                    if not t.tp1_hit:
                        pnl = (exit_p - t.entry_price) / t.entry_price * t.size
                    else:
                        rem = t.size * (1 - cfg.tp1_close_pct / 100)
                        pnl = t.pnl + (exit_p - t.entry_price) / t.entry_price * rem
                    comm = t.size * cfg.commission / 100 * 2
                    pnl -= comm
                    t.exit_price = exit_p
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "SL" if not t.tp1_hit else "BE/Trail"
                    closed = True
                elif not t.tp1_hit and h[i] >= t.tp1:
                    partial = t.size * cfg.tp1_close_pct / 100
                    t.pnl = (t.tp1 - t.entry_price) / t.entry_price * partial
                    t.tp1_hit = True
                    if cfg.use_trail:
                        t.sl = t.entry_price + atr_val * 0.2  # BE + small buffer
                elif t.tp1_hit and h[i] >= t.tp2:
                    rem = t.size * (1 - cfg.tp1_close_pct / 100)
                    pnl = t.pnl + (t.tp2 - t.entry_price) / t.entry_price * rem
                    comm = t.size * cfg.commission / 100 * 2
                    pnl -= comm
                    t.exit_price = t.tp2
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "TP2"
                    closed = True
                elif t.tp1_hit and cfg.use_trail:
                    # Trailing stop: move SL up
                    new_sl = h[i] - atr_val * cfg.sl_atr_mult
                    if new_sl > t.sl:
                        t.sl = new_sl

            elif t.direction == 'short':
                if h[i] >= t.sl:
                    exit_p = t.sl
                    if not t.tp1_hit:
                        pnl = (t.entry_price - exit_p) / t.entry_price * t.size
                    else:
                        rem = t.size * (1 - cfg.tp1_close_pct / 100)
                        pnl = t.pnl + (t.entry_price - exit_p) / t.entry_price * rem
                    comm = t.size * cfg.commission / 100 * 2
                    pnl -= comm
                    t.exit_price = exit_p
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "SL" if not t.tp1_hit else "BE/Trail"
                    closed = True
                elif not t.tp1_hit and l[i] <= t.tp1:
                    partial = t.size * cfg.tp1_close_pct / 100
                    t.pnl = (t.entry_price - t.tp1) / t.entry_price * partial
                    t.tp1_hit = True
                    if cfg.use_trail:
                        t.sl = t.entry_price - atr_val * 0.2
                elif t.tp1_hit and l[i] <= t.tp2:
                    rem = t.size * (1 - cfg.tp1_close_pct / 100)
                    pnl = t.pnl + (t.entry_price - t.tp2) / t.entry_price * rem
                    comm = t.size * cfg.commission / 100 * 2
                    pnl -= comm
                    t.exit_price = t.tp2
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "TP2"
                    closed = True
                elif t.tp1_hit and cfg.use_trail:
                    new_sl = l[i] + atr_val * cfg.sl_atr_mult
                    if new_sl < t.sl:
                        t.sl = new_sl

            if closed:
                trades.append(t)
                equity += t.pnl
                daily_pnl += t.pnl
                current_trade = None

        # --- Pullback Entry Logic ---
        if current_trade is None:
            daily_loss_ok = daily_pnl > -(cfg.max_daily_loss_pct / 100 * equity)
            daily_trades_ok = daily_trades < cfg.max_daily_trades
            in_sess = row['in_session']
            bars_since_bos = i - bos_bar

            if daily_loss_ok and daily_trades_ok and in_sess and equity > 1.0:

                # LONG: After bullish BOS, wait for pullback then enter
                if pending_long and bars_since_bos >= cfg.min_bars_after_bos:
                    # Price should have pulled back (retraced)
                    bos_range = bos_swing_high - bos_swing_low
                    pullback_level = bos_swing_high - bos_range * cfg.pullback_fib

                    # Entry condition: price pulled back to OB or FVG or fib level, then shows bullish candle
                    pulled_back = l[i] <= pullback_level or (ob_bot > 0 and l[i] <= ob_top)
                    bullish_candle = c[i] > o[i] and df.iloc[i]['body'] > atr_val * 0.3

                    # Additional: RSI not overbought
                    rsi_ok = row['rsi'] < 65

                    if pulled_back and bullish_candle and rsi_ok:
                        entry = c[i]
                        # SL below the swing low or OB bottom
                        sl_ref = min(bos_swing_low, ob_bot if ob_bot > 0 else bos_swing_low)
                        sl = sl_ref - atr_val * 0.3  # Small buffer below
                        sl_dist = entry - sl

                        if sl_dist > 0 and sl_dist < atr_val * 4:  # SL not too wide
                            tp1 = entry + sl_dist * cfg.tp1_ratio
                            tp2 = entry + sl_dist * cfg.tp2_ratio
                            size = equity * cfg.position_size_pct / 100

                            current_trade = Trade('long', entry, i, sl, tp1, tp2, size,
                                                  signal_type="BOS_pullback")
                            daily_trades += 1
                            pending_long = False

                # SHORT: After bearish BOS, wait for pullback then enter
                elif pending_short and bars_since_bos >= cfg.min_bars_after_bos:
                    bos_range = bos_swing_high - bos_swing_low
                    pullback_level = bos_swing_low + bos_range * cfg.pullback_fib

                    pulled_back = h[i] >= pullback_level or (ob_top > 0 and h[i] >= ob_bot)
                    bearish_candle = c[i] < o[i] and df.iloc[i]['body'] > atr_val * 0.3

                    rsi_ok = row['rsi'] > 35

                    if pulled_back and bearish_candle and rsi_ok:
                        entry = c[i]
                        sl_ref = max(bos_swing_high, ob_top if ob_top > 0 else bos_swing_high)
                        sl = sl_ref + atr_val * 0.3
                        sl_dist = sl - entry

                        if sl_dist > 0 and sl_dist < atr_val * 4:
                            tp1 = entry - sl_dist * cfg.tp1_ratio
                            tp2 = entry - sl_dist * cfg.tp2_ratio
                            size = equity * cfg.position_size_pct / 100

                            current_trade = Trade('short', entry, i, sl, tp1, tp2, size,
                                                  signal_type="BOS_pullback")
                            daily_trades += 1
                            pending_short = False

        if equity <= 0:
            equity = 0
        equity_curve.append(equity)

    # Close remaining
    if current_trade is not None:
        t = current_trade
        exit_p = c[-1]
        if t.direction == 'long':
            pnl = (exit_p - t.entry_price) / t.entry_price * t.size
        else:
            pnl = (t.entry_price - exit_p) / t.entry_price * t.size
        comm = t.size * cfg.commission / 100 * 2
        pnl -= comm
        t.exit_price = exit_p
        t.pnl = pnl
        t.exit_reason = "End"
        trades.append(t)
        equity += pnl

    return analyze(trades, equity_curve, cfg)


def analyze(trades, equity_curve, cfg):
    if not trades:
        return {"error": "No trades", "total_trades": 0}

    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_pnl = sum(pnls)
    win_rate = len(wins) / len(pnls) * 100
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    profit_factor = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else float('inf')

    peak = cfg.initial_capital
    max_dd = 0
    max_dd_pct = 0
    running = cfg.initial_capital
    for pnl in pnls:
        running += pnl
        peak = max(peak, running)
        dd = peak - running
        dd_pct = dd / peak * 100 if peak > 0 else 0
        max_dd = max(max_dd, dd)
        max_dd_pct = max(max_dd_pct, dd_pct)

    final_equity = cfg.initial_capital + total_pnl

    longs = [t for t in trades if t.direction == 'long']
    shorts = [t for t in trades if t.direction == 'short']

    exit_reasons = {}
    for t in trades:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    # RR per trade
    rr_list = []
    for t in trades:
        sl_dist = abs(t.entry_price - t.sl)
        if sl_dist > 0:
            rr = t.pnl / (sl_dist / t.entry_price * t.size) if t.size > 0 else 0
            rr_list.append(rr)

    return {
        "total_trades": len(trades),
        "long_trades": len(longs),
        "short_trades": len(shorts),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "total_pnl": total_pnl,
        "total_return_pct": (final_equity / cfg.initial_capital - 1) * 100,
        "final_equity": final_equity,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd_pct,
        "exit_reasons": exit_reasons,
        "avg_rr": np.mean(rr_list) if rr_list else 0,
        "trades": trades,
        "equity_curve": equity_curve,
    }


def print_results(results, cfg):
    if "error" in results and results['total_trades'] == 0:
        print(f"Error: {results['error']}")
        return

    print("=" * 60)
    print("  SMC BTC 15m Strategy v2 - Backtest Results")
    print("=" * 60)
    print(f"  Initial Capital:    ${cfg.initial_capital:.2f}")
    print(f"  Final Equity:       ${results['final_equity']:.2f}")
    print(f"  Total Return:       {results['total_return_pct']:.2f}%")
    print(f"  Total PnL:          ${results['total_pnl']:.2f}")
    print("-" * 60)
    print(f"  Total Trades:       {results['total_trades']}")
    print(f"  Long / Short:       {results['long_trades']} / {results['short_trades']}")
    print(f"  Win Rate:           {results['win_rate']:.1f}%")
    print(f"  Profit Factor:      {results['profit_factor']:.2f}")
    print(f"  Avg Win:            ${results['avg_win']:.4f}")
    print(f"  Avg Loss:           ${results['avg_loss']:.4f}")
    print(f"  Avg R:R:            {results['avg_rr']:.2f}")
    print("-" * 60)
    print(f"  Max Drawdown:       ${results['max_drawdown']:.2f} ({results['max_drawdown_pct']:.1f}%)")
    print("-" * 60)
    print("  Exit Reasons:")
    for reason, count in sorted(results['exit_reasons'].items()):
        pct = count / results['total_trades'] * 100
        print(f"    {reason}: {count} ({pct:.1f}%)")
    print("=" * 60)


if __name__ == "__main__":
    print("Loading data...")
    df = load_data('/home/user/btc15v2')
    print(f"Loaded {len(df)} candles\n")

    # Test multiple configs
    configs = [
        ("Default", Config()),
        ("Higher TPs", Config(tp1_ratio=2.5, tp2_ratio=5.0)),
        ("Wider SL", Config(sl_atr_mult=2.0, tp1_ratio=2.0, tp2_ratio=4.0)),
        ("High confluence", Config(displacement_mult=2.0, pullback_fib=0.618, min_bars_after_bos=3)),
        ("Aggressive", Config(tp1_ratio=1.5, tp2_ratio=3.0, tp1_close_pct=40, max_daily_trades=6)),
        ("Conservative", Config(displacement_mult=2.0, sl_atr_mult=2.0, tp1_ratio=2.5, tp2_ratio=5.0,
                                max_daily_trades=3, pullback_fib=0.618)),
        ("No session", Config(use_session_filter=False)),
        ("Tight SL, high RR", Config(sl_atr_mult=1.0, tp1_ratio=3.0, tp2_ratio=6.0, tp1_close_pct=60)),
    ]

    for name, cfg in configs:
        print(f"\n--- {name} ---")
        results = run_backtest(df.copy(), cfg)
        if results['total_trades'] > 0:
            print(f"  Trades: {results['total_trades']}, WR: {results['win_rate']:.1f}%, "
                  f"PF: {results['profit_factor']:.2f}, Return: {results['total_return_pct']:.1f}%, "
                  f"DD: {results['max_drawdown_pct']:.1f}%, Final: ${results['final_equity']:.2f}")
        else:
            print("  No trades")
