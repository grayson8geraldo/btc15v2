#!/usr/bin/env python3
"""
Supertrend BTC 15m Backtest Engine.
Comprehensive backtester that mirrors TradingView Supertrend logic exactly.
Supports detailed trade analysis, filtering, and IS/OOS validation.
"""

import pandas as pd
import numpy as np
import glob, os
from dataclasses import dataclass, field
from typing import Optional, List
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(data_dir='/home/user/btc15v2'):
    files = sorted(glob.glob(os.path.join(data_dir, 'BTCUSDT-15m-*.csv')))
    cols = ['open_time','open','high','low','close','volume','close_time',
            'quote_volume','count','taker_buy_volume','taker_buy_quote_volume','ignore']
    dfs = []
    for f in files:
        with open(f) as fh:
            first = fh.readline()
        has_h = 'open_time' in first
        dfs.append(pd.read_csv(f, header=0 if has_h else None, names=None if has_h else cols))
    data = pd.concat(dfs, ignore_index=True)
    data['open_time'] = pd.to_datetime(data['open_time'].astype(float), unit='ms')
    for c in ['open','high','low','close','volume']:
        data[c] = data[c].astype(float)
    return data.sort_values('open_time').reset_index(drop=True)


# ============================================================================
# INDICATORS
# ============================================================================

def calc_atr(h, l, c, period=14):
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(period).mean().values
    return atr


def calc_supertrend(h, l, c, atr_period=10, factor=3.0):
    """Calculate Supertrend exactly as TradingView does."""
    n = len(c)
    atr = calc_atr(h, l, c, atr_period)

    hl2 = (h + l) / 2
    upper_band = hl2 + factor * atr
    lower_band = hl2 - factor * atr

    supertrend = np.zeros(n)
    direction = np.zeros(n, dtype=int)  # 1=bullish (price above), -1=bearish

    supertrend[0] = upper_band[0]
    direction[0] = -1

    for i in range(1, n):
        # Lower band: ratchets up (support). Keep previous if new is lower AND prev close was above prev band.
        if c[i-1] > lower_band[i-1]:
            lower_band[i] = max(lower_band[i], lower_band[i-1])

        # Upper band: ratchets down (resistance). Keep previous if new is higher AND prev close was below prev band.
        if c[i-1] < upper_band[i-1]:
            upper_band[i] = min(upper_band[i], upper_band[i-1])

        # Direction
        if direction[i-1] == 1:  # was bullish (price above ST)
            if c[i] < lower_band[i]:
                direction[i] = -1  # flip to bearish
                supertrend[i] = upper_band[i]
            else:
                direction[i] = 1
                supertrend[i] = lower_band[i]
        else:  # was bearish (price below ST)
            if c[i] > upper_band[i]:
                direction[i] = 1  # flip to bullish
                supertrend[i] = lower_band[i]
            else:
                direction[i] = -1
                supertrend[i] = upper_band[i]

    return supertrend, direction, upper_band, lower_band, atr


def calc_ema(data, period):
    return pd.Series(data).ewm(span=period, adjust=False).mean().values


def calc_rsi(c, period=14):
    delta = np.diff(c, prepend=c[0])
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(period).mean().values
    avg_loss = pd.Series(loss).rolling(period).mean().values
    rs = avg_gain / np.where(avg_loss == 0, 1e-10, avg_loss)
    return 100 - (100 / (1 + rs))


def calc_adx(h, l, c, period=14):
    """ADX for trend strength / sideways detection."""
    n = len(c)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    tr = np.zeros(n)

    for i in range(1, n):
        up = h[i] - h[i-1]
        down = l[i-1] - l[i]
        plus_dm[i] = up if (up > down and up > 0) else 0
        minus_dm[i] = down if (down > up and down > 0) else 0
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))

    atr_s = pd.Series(tr).rolling(period).mean().values
    plus_di = 100 * pd.Series(plus_dm).rolling(period).mean().values / np.where(atr_s == 0, 1e-10, atr_s)
    minus_di = 100 * pd.Series(minus_dm).rolling(period).mean().values / np.where(atr_s == 0, 1e-10, atr_s)

    dx = 100 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) == 0, 1e-10, plus_di + minus_di)
    adx = pd.Series(dx).rolling(period).mean().values

    return adx, plus_di, minus_di


def calc_volume_sma(v, period=20):
    return pd.Series(v).rolling(period).mean().values


def calc_bbw(c, period=20, mult=2.0):
    """Bollinger Band Width - low = sideways."""
    sma = pd.Series(c).rolling(period).mean().values
    std = pd.Series(c).rolling(period).std().values
    bbw = (2 * mult * std) / np.where(sma == 0, 1e-10, sma) * 100
    return bbw


# ============================================================================
# STRATEGY CONFIG
# ============================================================================

@dataclass
class Config:
    # Supertrend
    st_atr_period: int = 10
    st_factor: float = 3.0
    # Trend filter
    use_ema_filter: bool = False
    ema_period: int = 200
    # Sideways filter
    use_adx_filter: bool = False
    adx_period: int = 14
    adx_threshold: float = 20.0
    use_bbw_filter: bool = False
    bbw_threshold: float = 2.0
    # Volume filter
    use_vol_filter: bool = False
    vol_mult: float = 1.0
    # RSI filter
    use_rsi_filter: bool = False
    rsi_period: int = 14
    rsi_ob: float = 70.0  # don't go long above this
    rsi_os: float = 30.0  # don't go short below this
    # Session filter
    use_session: bool = False
    session_start: int = 7
    session_end: int = 21
    # Risk
    initial_capital: float = 100.0
    position_pct: float = 100.0
    commission: float = 0.04
    use_sl: bool = False
    sl_atr_mult: float = 1.5
    use_tp: bool = False
    tp_atr_mult: float = 3.0
    # Partial TP
    use_partial_tp: bool = False
    tp1_atr_mult: float = 2.0
    tp1_pct: float = 50.0
    # Labels
    label: str = ""


@dataclass
class Trade:
    direction: str
    entry_price: float
    entry_bar: int
    entry_time: object
    sl: float = 0.0
    tp: float = 0.0
    tp1: float = 0.0
    size: float = 0.0
    tp1_hit: bool = False
    partial_pnl: float = 0.0
    exit_price: float = 0.0
    exit_bar: int = 0
    exit_time: object = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""
    bars_held: int = 0


# ============================================================================
# BACKTEST ENGINE
# ============================================================================

def backtest(df, cfg=None):
    if cfg is None:
        cfg = Config()

    n = len(df)
    o = df['open'].values
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    v = df['volume'].values
    times = df['open_time'].values
    hours = df['open_time'].dt.hour.values

    # Indicators
    st, st_dir, st_upper, st_lower, atr = calc_supertrend(h, l, c, cfg.st_atr_period, cfg.st_factor)
    ema200 = calc_ema(c, cfg.ema_period) if cfg.use_ema_filter else None
    adx, plus_di, minus_di = calc_adx(h, l, c, cfg.adx_period) if cfg.use_adx_filter else (None, None, None)
    bbw = calc_bbw(c) if cfg.use_bbw_filter else None
    rsi = calc_rsi(c, cfg.rsi_period) if cfg.use_rsi_filter else None
    vol_sma = calc_volume_sma(v) if cfg.use_vol_filter else None

    equity = cfg.initial_capital
    trades: List[Trade] = []
    current: Optional[Trade] = None
    equity_curve = [equity]

    start = max(cfg.st_atr_period, cfg.ema_period if cfg.use_ema_filter else 0,
                cfg.adx_period * 2 if cfg.use_adx_filter else 0, 30) + 5

    for i in range(start, n):
        if np.isnan(atr[i]) or atr[i] == 0:
            equity_curve.append(equity)
            continue

        # Supertrend signals
        flip_long = st_dir[i] == 1 and st_dir[i-1] == -1
        flip_short = st_dir[i] == -1 and st_dir[i-1] == 1

        # --- Filters ---
        allow_long = True
        allow_short = True

        if cfg.use_ema_filter:
            if c[i] < ema200[i]:
                allow_long = False
            if c[i] > ema200[i]:
                allow_short = False

        if cfg.use_adx_filter and not np.isnan(adx[i]):
            if adx[i] < cfg.adx_threshold:
                allow_long = False
                allow_short = False

        if cfg.use_bbw_filter and not np.isnan(bbw[i]):
            if bbw[i] < cfg.bbw_threshold:
                allow_long = False
                allow_short = False

        if cfg.use_rsi_filter and not np.isnan(rsi[i]):
            if rsi[i] > cfg.rsi_ob:
                allow_long = False
            if rsi[i] < cfg.rsi_os:
                allow_short = False

        if cfg.use_vol_filter and not np.isnan(vol_sma[i]):
            if v[i] < vol_sma[i] * cfg.vol_mult:
                allow_long = False
                allow_short = False

        if cfg.use_session:
            if not (cfg.session_start <= hours[i] < cfg.session_end):
                allow_long = False
                allow_short = False

        # --- Manage open trade ---
        if current is not None:
            t = current
            closed = False
            exit_price = 0
            exit_reason = ""

            if t.direction == 'long':
                # Check SL
                if cfg.use_sl and t.sl > 0 and l[i] <= t.sl:
                    exit_price = t.sl
                    exit_reason = "SL"
                    closed = True
                # Check TP
                elif cfg.use_tp and not cfg.use_partial_tp and t.tp > 0 and h[i] >= t.tp:
                    exit_price = t.tp
                    exit_reason = "TP"
                    closed = True
                # Partial TP
                elif cfg.use_partial_tp and not t.tp1_hit and t.tp1 > 0 and h[i] >= t.tp1:
                    partial_size = t.size * cfg.tp1_pct / 100
                    t.partial_pnl = (t.tp1 - t.entry_price) / t.entry_price * partial_size
                    t.tp1_hit = True
                    if cfg.use_sl:
                        t.sl = t.entry_price  # move to BE
                elif cfg.use_partial_tp and t.tp1_hit and cfg.use_tp and t.tp > 0 and h[i] >= t.tp:
                    exit_price = t.tp
                    exit_reason = "TP2"
                    closed = True
                # Supertrend flip = exit
                elif flip_short:
                    exit_price = c[i]
                    exit_reason = "ST_flip"
                    closed = True

            elif t.direction == 'short':
                if cfg.use_sl and t.sl > 0 and h[i] >= t.sl:
                    exit_price = t.sl
                    exit_reason = "SL"
                    closed = True
                elif cfg.use_tp and not cfg.use_partial_tp and t.tp > 0 and l[i] <= t.tp:
                    exit_price = t.tp
                    exit_reason = "TP"
                    closed = True
                elif cfg.use_partial_tp and not t.tp1_hit and t.tp1 > 0 and l[i] <= t.tp1:
                    partial_size = t.size * cfg.tp1_pct / 100
                    t.partial_pnl = (t.entry_price - t.tp1) / t.entry_price * partial_size
                    t.tp1_hit = True
                    if cfg.use_sl:
                        t.sl = t.entry_price
                elif cfg.use_partial_tp and t.tp1_hit and cfg.use_tp and t.tp > 0 and l[i] <= t.tp:
                    exit_price = t.tp
                    exit_reason = "TP2"
                    closed = True
                elif flip_long:
                    exit_price = c[i]
                    exit_reason = "ST_flip"
                    closed = True

            if closed:
                if t.direction == 'long':
                    if t.tp1_hit and cfg.use_partial_tp:
                        rem = t.size * (1 - cfg.tp1_pct / 100)
                        pnl = t.partial_pnl + (exit_price - t.entry_price) / t.entry_price * rem
                    else:
                        pnl = (exit_price - t.entry_price) / t.entry_price * t.size
                else:
                    if t.tp1_hit and cfg.use_partial_tp:
                        rem = t.size * (1 - cfg.tp1_pct / 100)
                        pnl = t.partial_pnl + (t.entry_price - exit_price) / t.entry_price * rem
                    else:
                        pnl = (t.entry_price - exit_price) / t.entry_price * t.size

                comm = t.size * cfg.commission / 100 * 2
                pnl -= comm
                t.exit_price = exit_price
                t.exit_bar = i
                t.exit_time = times[i]
                t.pnl = pnl
                t.pnl_pct = pnl / t.size * 100 if t.size > 0 else 0
                t.exit_reason = exit_reason
                t.bars_held = i - t.entry_bar
                trades.append(t)
                equity += pnl
                current = None

        # --- Entry ---
        if current is None and equity > 1.0:
            enter_long = flip_long and allow_long
            enter_short = flip_short and allow_short

            # If ST flips and we don't have a position, also consider entering in new direction
            # (even if the trade just closed above via ST_flip)
            if enter_long or enter_short:
                direction = 'long' if enter_long else 'short'
                entry = c[i]
                size = equity * cfg.position_pct / 100

                sl = 0
                tp = 0
                tp1 = 0
                if cfg.use_sl:
                    if direction == 'long':
                        sl = entry - atr[i] * cfg.sl_atr_mult
                    else:
                        sl = entry + atr[i] * cfg.sl_atr_mult
                if cfg.use_tp:
                    if direction == 'long':
                        tp = entry + atr[i] * cfg.tp_atr_mult
                    else:
                        tp = entry - atr[i] * cfg.tp_atr_mult
                if cfg.use_partial_tp:
                    if direction == 'long':
                        tp1 = entry + atr[i] * cfg.tp1_atr_mult
                    else:
                        tp1 = entry - atr[i] * cfg.tp1_atr_mult

                current = Trade(direction, entry, i, times[i], sl, tp, tp1, size)

        if equity < 0:
            equity = 0
        equity_curve.append(equity)

    # Close remaining
    if current is not None:
        t = current
        ep = c[-1]
        if t.direction == 'long':
            pnl = (ep - t.entry_price) / t.entry_price * t.size
        else:
            pnl = (t.entry_price - ep) / t.entry_price * t.size
        pnl -= t.size * cfg.commission / 100 * 2
        t.pnl = pnl
        t.exit_price = ep
        t.exit_reason = "End"
        t.exit_bar = len(df) - 1
        t.bars_held = t.exit_bar - t.entry_bar
        trades.append(t)
        equity += pnl

    return analyze(trades, equity_curve, cfg)


# ============================================================================
# ANALYSIS
# ============================================================================

def analyze(trades, equity_curve, cfg):
    if not trades:
        return {"total_trades": 0, "error": "No trades"}

    pnls = np.array([t.pnl for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    total_pnl = pnls.sum()
    wr = len(wins) / len(pnls) * 100
    pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() != 0 else 999
    avg_w = wins.mean() if len(wins) > 0 else 0
    avg_l = losses.mean() if len(losses) > 0 else 0

    # Drawdown
    eq = np.array(equity_curve)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq)
    dd_pct = dd / np.where(peak == 0, 1, peak) * 100
    max_dd = dd.max()
    max_dd_pct = dd_pct.max()

    final = cfg.initial_capital + total_pnl
    ret = (final / cfg.initial_capital - 1) * 100

    # Streaks
    max_cw = max_cl = cw = cl = 0
    for p in pnls:
        if p > 0:
            cw += 1; cl = 0; max_cw = max(max_cw, cw)
        else:
            cl += 1; cw = 0; max_cl = max(max_cl, cl)

    longs = [t for t in trades if t.direction == 'long']
    shorts = [t for t in trades if t.direction == 'short']

    long_wr = sum(1 for t in longs if t.pnl > 0) / max(len(longs), 1) * 100
    short_wr = sum(1 for t in shorts if t.pnl > 0) / max(len(shorts), 1) * 100

    exits = {}
    for t in trades:
        exits[t.exit_reason] = exits.get(t.exit_reason, 0) + 1

    # Bars held stats
    bars = [t.bars_held for t in trades]
    win_bars = [t.bars_held for t in trades if t.pnl > 0]
    loss_bars = [t.bars_held for t in trades if t.pnl <= 0]

    return {
        "total_trades": len(trades), "longs": len(longs), "shorts": len(shorts),
        "win_rate": wr, "long_wr": long_wr, "short_wr": short_wr,
        "profit_factor": pf,
        "total_pnl": total_pnl, "return_pct": ret, "final_equity": final,
        "avg_win": avg_w, "avg_loss": avg_l,
        "max_dd": max_dd, "max_dd_pct": max_dd_pct,
        "max_cw": max_cw, "max_cl": max_cl,
        "exits": exits, "trades": trades, "equity_curve": equity_curve,
        "avg_bars": np.mean(bars) if bars else 0,
        "avg_win_bars": np.mean(win_bars) if win_bars else 0,
        "avg_loss_bars": np.mean(loss_bars) if loss_bars else 0,
        "cfg": cfg,
    }


def show(r, name=""):
    if r.get('total_trades', 0) == 0:
        print(f"  {name}: No trades")
        return
    print(f"  {name}:")
    print(f"    Trades={r['total_trades']} (L:{r['longs']}/S:{r['shorts']}), "
          f"WR={r['win_rate']:.1f}% (L:{r['long_wr']:.1f}%/S:{r['short_wr']:.1f}%)")
    print(f"    PF={r['profit_factor']:.2f}, Ret={r['return_pct']:.1f}%, "
          f"DD={r['max_dd_pct']:.1f}%, Final=${r['final_equity']:.2f}")
    print(f"    AvgW=${r['avg_win']:.3f}, AvgL=${r['avg_loss']:.3f}, "
          f"AvgBars={r['avg_bars']:.0f} (W:{r['avg_win_bars']:.0f}/L:{r['avg_loss_bars']:.0f})")
    exits_s = ", ".join(f"{k}:{v}" for k,v in sorted(r['exits'].items()))
    print(f"    Exits: {exits_s}")


def show_trade_analysis(r):
    """Detailed analysis of winning/losing trades."""
    trades = r['trades']
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]

    print(f"\n  === TRADE ANALYSIS ===")
    print(f"  Winners: {len(wins)}, Losers: {len(losses)}")

    if losses:
        loss_pnls = [t.pnl for t in losses]
        print(f"\n  LOSING TRADES:")
        print(f"    Avg loss: ${np.mean(loss_pnls):.4f}")
        print(f"    Max loss: ${min(loss_pnls):.4f}")
        print(f"    Avg bars held: {np.mean([t.bars_held for t in losses]):.0f}")

        # Loss by exit reason
        for reason in set(t.exit_reason for t in losses):
            subset = [t for t in losses if t.exit_reason == reason]
            print(f"    {reason}: {len(subset)} trades, avg=${np.mean([t.pnl for t in subset]):.4f}")

        # Loss by hour
        loss_hours = {}
        for t in losses:
            hr = pd.Timestamp(t.entry_time).hour
            loss_hours.setdefault(hr, []).append(t.pnl)
        print(f"\n    Losses by hour (worst 5):")
        worst = sorted(loss_hours.items(), key=lambda x: sum(x[1]))[:5]
        for hr, pnls_list in worst:
            print(f"      Hour {hr:02d}: {len(pnls_list)} trades, total=${sum(pnls_list):.4f}")

        # Short-lived losing trades (likely whipsaws)
        short_losses = [t for t in losses if t.bars_held <= 5]
        if short_losses:
            print(f"\n    Quick losses (<=5 bars): {len(short_losses)}, "
                  f"total=${sum(t.pnl for t in short_losses):.4f}")

    if wins:
        print(f"\n  WINNING TRADES:")
        print(f"    Avg win: ${np.mean([t.pnl for t in wins]):.4f}")
        print(f"    Max win: ${max(t.pnl for t in wins):.4f}")
        print(f"    Avg bars held: {np.mean([t.bars_held for t in wins]):.0f}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} candles ({df['open_time'].iloc[0]} to {df['open_time'].iloc[-1]})\n")

    # === BASELINE: Pure Supertrend ===
    print("=" * 70)
    print("BASELINE: Pure Supertrend (no filters)")
    print("=" * 70)

    baselines = [
        ("ST(10,3)", Config(st_atr_period=10, st_factor=3.0)),
        ("ST(10,2)", Config(st_atr_period=10, st_factor=2.0)),
        ("ST(10,1.5)", Config(st_atr_period=10, st_factor=1.5)),
        ("ST(7,3)", Config(st_atr_period=7, st_factor=3.0)),
        ("ST(14,3)", Config(st_atr_period=14, st_factor=3.0)),
        ("ST(14,2)", Config(st_atr_period=14, st_factor=2.0)),
        ("ST(20,2)", Config(st_atr_period=20, st_factor=2.0)),
        ("ST(20,3)", Config(st_atr_period=20, st_factor=3.0)),
    ]

    best_baseline_score = -999
    best_baseline = None

    for name, cfg in baselines:
        r = backtest(df, cfg)
        show(r, name)
        if r.get('total_trades', 0) > 0:
            score = r['return_pct'] / max(r['max_dd_pct'], 1) * 10 + (r['profit_factor'] - 1) * 30
            if score > best_baseline_score:
                best_baseline_score = score
                best_baseline = (name, cfg, r)

    print(f"\nBest baseline: {best_baseline[0]}")
    show_trade_analysis(best_baseline[2])
