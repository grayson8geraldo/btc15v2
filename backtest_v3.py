#!/usr/bin/env python3
"""
SMC BTC 15m Strategy v3 - ICT-style entry model
Pattern: Liquidity Sweep → Displacement → FVG/OB Fill Entry

The core logic:
1. Establish trend via EMA200 + structure
2. Wait for price to sweep liquidity (equal highs/lows or swing levels)
3. After sweep, look for DISPLACEMENT (strong engulfing/impulse move in trend direction)
4. The displacement creates an FVG and OB
5. Enter when price retraces into the FVG/OB zone
6. SL below/above the sweep level
7. TP at next liquidity pool or fixed R:R

This is the highest probability SMC setup.
"""

import pandas as pd
import numpy as np
import glob
import os
from dataclasses import dataclass
from typing import Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')


@dataclass
class Trade:
    direction: str
    entry_price: float
    entry_bar: int
    entry_time: str
    sl: float
    tp1: float
    tp2: float
    size: float
    tp1_hit: bool = False
    exit_price: float = 0.0
    exit_bar: int = 0
    pnl: float = 0.0
    exit_reason: str = ""


@dataclass
class FVG:
    top: float
    bot: float
    bar: int
    direction: str  # 'bull' or 'bear'
    filled: bool = False


@dataclass
class Config:
    initial_capital: float = 100.0
    commission: float = 0.04
    # Trend
    ema_len: int = 200
    ema_fast: int = 50
    # Swing detection
    swing_len: int = 10
    # Displacement
    disp_atr_mult: float = 1.5
    # FVG
    fvg_min_pct: float = 0.1
    fvg_max_age: int = 30
    # Entry
    require_sweep: bool = True
    sweep_lookback: int = 50
    entry_limit_in_fvg: bool = True  # Enter at 50% of FVG
    # Risk
    sl_buffer_atr: float = 0.3
    tp1_rr: float = 2.0
    tp2_rr: float = 4.0
    tp1_pct: float = 50.0
    use_trail: bool = True
    trail_atr: float = 1.5
    position_pct: float = 95.0
    max_daily_trades: int = 4
    max_daily_loss: float = 5.0
    # Session
    use_session: bool = True
    session_start: int = 7   # UTC
    session_end: int = 21    # UTC
    # Max SL distance
    max_sl_atr: float = 3.0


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


def run(df, cfg=None):
    if cfg is None:
        cfg = Config()

    n = len(df)
    o = df['open'].values
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    v = df['volume'].values
    times = df['open_time'].values

    # Pre-compute indicators
    # ATR 14
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).rolling(14).mean().values

    # EMAs
    ema200 = pd.Series(c).ewm(span=cfg.ema_len, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=cfg.ema_fast, adjust=False).mean().values

    # Volume SMA
    vol_sma = pd.Series(v).rolling(20).mean().values

    # Session hour
    hours = df['open_time'].dt.hour.values
    days = df['open_time'].dt.date.values

    # Body
    body = np.abs(c - o)
    bullish = c > o
    bearish = c < o

    # --- Find all swing points ---
    sl = cfg.swing_len
    swing_h = np.full(n, np.nan)
    swing_l = np.full(n, np.nan)

    for i in range(sl, n - sl):
        is_sh = True
        is_sl = True
        for j in range(1, sl + 1):
            if h[i] < h[i-j] or h[i] < h[i+j]:
                is_sh = False
            if l[i] > l[i-j] or l[i] > l[i+j]:
                is_sl = False
            if not is_sh and not is_sl:
                break
        if is_sh:
            swing_h[i] = h[i]
        if is_sl:
            swing_l[i] = l[i]

    # --- Backtest ---
    equity = cfg.initial_capital
    trades = []
    current_trade = None
    daily_trades = 0
    daily_pnl = 0.0
    current_day = None

    # Track recent swing levels for liquidity
    recent_swing_highs: List[Tuple[int, float]] = []
    recent_swing_lows: List[Tuple[int, float]] = []

    # Track FVGs
    active_bull_fvgs: List[FVG] = []
    active_bear_fvgs: List[FVG] = []

    # Track sweep state
    sweep_low_detected = False
    sweep_high_detected = False
    sweep_bar = 0
    sweep_level = 0.0

    # Track displacement after sweep
    disp_detected = False
    disp_bar = 0

    start = max(cfg.ema_len + 10, sl * 2 + 5)

    for i in range(start, n):
        if np.isnan(atr[i]) or atr[i] == 0:
            continue

        # Daily reset
        day = days[i]
        if day != current_day:
            daily_trades = 0
            daily_pnl = 0.0
            current_day = day

        # Session filter
        in_session = True
        if cfg.use_session:
            in_session = cfg.session_start <= hours[i] < cfg.session_end

        # --- Update swing levels ---
        if not np.isnan(swing_h[i]):
            recent_swing_highs.append((i, swing_h[i]))
            if len(recent_swing_highs) > 10:
                recent_swing_highs.pop(0)

        if not np.isnan(swing_l[i]):
            recent_swing_lows.append((i, swing_l[i]))
            if len(recent_swing_lows) > 10:
                recent_swing_lows.pop(0)

        # --- Detect FVGs ---
        if i >= 2:
            # Bullish FVG: candle[0].low > candle[2].high (gap up)
            fvg_size = l[i] - h[i-2]
            if fvg_size > 0 and (fvg_size / c[i] * 100) >= cfg.fvg_min_pct:
                active_bull_fvgs.append(FVG(top=l[i], bot=h[i-2], bar=i, direction='bull'))

            # Bearish FVG: candle[2].low > candle[0].high (gap down)
            fvg_size = l[i-2] - h[i]
            if fvg_size > 0 and (fvg_size / c[i] * 100) >= cfg.fvg_min_pct:
                active_bear_fvgs.append(FVG(top=l[i-2], bot=h[i], bar=i, direction='bear'))

        # Clean old FVGs
        active_bull_fvgs = [f for f in active_bull_fvgs if (i - f.bar) <= cfg.fvg_max_age and not f.filled]
        active_bear_fvgs = [f for f in active_bear_fvgs if (i - f.bar) <= cfg.fvg_max_age and not f.filled]

        # Mark filled FVGs
        for fvg in active_bull_fvgs:
            if l[i] < fvg.bot:
                fvg.filled = True
        for fvg in active_bear_fvgs:
            if h[i] > fvg.top:
                fvg.filled = True

        # --- Trend ---
        bull_trend = c[i] > ema200[i] and ema50[i] > ema200[i]
        bear_trend = c[i] < ema200[i] and ema50[i] < ema200[i]

        # --- Liquidity Sweep Detection ---
        # Sweep LOW (bullish setup): price takes out a swing low then closes back above
        if not sweep_low_detected and bull_trend and len(recent_swing_lows) >= 2:
            for idx, (sb, sv) in enumerate(recent_swing_lows[:-1]):  # Skip the most recent
                if l[i] < sv and c[i] > sv:  # Swept and closed back above
                    sweep_low_detected = True
                    sweep_high_detected = False
                    sweep_bar = i
                    sweep_level = sv
                    disp_detected = False
                    break

        # Sweep HIGH (bearish setup): price takes out a swing high then closes back below
        if not sweep_high_detected and bear_trend and len(recent_swing_highs) >= 2:
            for idx, (sb, sv) in enumerate(recent_swing_highs[:-1]):
                if h[i] > sv and c[i] < sv:
                    sweep_high_detected = True
                    sweep_low_detected = False
                    sweep_bar = i
                    sweep_level = sv
                    disp_detected = False
                    break

        # --- Displacement after sweep ---
        if sweep_low_detected and not disp_detected and (i - sweep_bar) <= 10:
            # Look for strong bullish candle (displacement)
            if bullish[i] and body[i] > atr[i] * cfg.disp_atr_mult and v[i] > vol_sma[i]:
                disp_detected = True
                disp_bar = i

        if sweep_high_detected and not disp_detected and (i - sweep_bar) <= 10:
            if bearish[i] and body[i] > atr[i] * cfg.disp_atr_mult and v[i] > vol_sma[i]:
                disp_detected = True
                disp_bar = i

        # Cancel sweep if too old
        if sweep_low_detected and (i - sweep_bar) > 30:
            sweep_low_detected = False
            disp_detected = False
        if sweep_high_detected and (i - sweep_bar) > 30:
            sweep_high_detected = False
            disp_detected = False

        # --- Manage trade ---
        if current_trade is not None:
            t = current_trade
            closed = False

            if t.direction == 'long':
                if l[i] <= t.sl:
                    pnl_calc = _calc_pnl(t, t.sl, cfg, is_sl=True)
                    t.pnl = pnl_calc
                    t.exit_price = t.sl
                    t.exit_bar = i
                    t.exit_reason = "SL" if not t.tp1_hit else "Trail"
                    closed = True
                elif not t.tp1_hit and h[i] >= t.tp1:
                    partial = t.size * cfg.tp1_pct / 100
                    t.pnl = (t.tp1 - t.entry_price) / t.entry_price * partial
                    t.tp1_hit = True
                    if cfg.use_trail:
                        t.sl = t.entry_price  # BE
                elif t.tp1_hit and h[i] >= t.tp2:
                    rem = t.size * (1 - cfg.tp1_pct / 100)
                    pnl = t.pnl + (t.tp2 - t.entry_price) / t.entry_price * rem
                    pnl -= t.size * cfg.commission / 100 * 2
                    t.pnl = pnl
                    t.exit_price = t.tp2
                    t.exit_bar = i
                    t.exit_reason = "TP2"
                    closed = True
                elif t.tp1_hit and cfg.use_trail:
                    new_trail = c[i] - atr[i] * cfg.trail_atr
                    if new_trail > t.sl:
                        t.sl = new_trail

            elif t.direction == 'short':
                if h[i] >= t.sl:
                    pnl_calc = _calc_pnl(t, t.sl, cfg, is_sl=True)
                    t.pnl = pnl_calc
                    t.exit_price = t.sl
                    t.exit_bar = i
                    t.exit_reason = "SL" if not t.tp1_hit else "Trail"
                    closed = True
                elif not t.tp1_hit and l[i] <= t.tp1:
                    partial = t.size * cfg.tp1_pct / 100
                    t.pnl = (t.entry_price - t.tp1) / t.entry_price * partial
                    t.tp1_hit = True
                    if cfg.use_trail:
                        t.sl = t.entry_price
                elif t.tp1_hit and l[i] <= t.tp2:
                    rem = t.size * (1 - cfg.tp1_pct / 100)
                    pnl = t.pnl + (t.entry_price - t.tp2) / t.entry_price * rem
                    pnl -= t.size * cfg.commission / 100 * 2
                    t.pnl = pnl
                    t.exit_price = t.tp2
                    t.exit_bar = i
                    t.exit_reason = "TP2"
                    closed = True
                elif t.tp1_hit and cfg.use_trail:
                    new_trail = c[i] + atr[i] * cfg.trail_atr
                    if new_trail < t.sl:
                        t.sl = new_trail

            if closed:
                trades.append(t)
                equity += t.pnl
                daily_pnl += t.pnl
                current_trade = None

        # --- Entry: price retraces into FVG after sweep + displacement ---
        if current_trade is None and in_session and equity > 1.0:
            daily_ok = daily_pnl > -(cfg.max_daily_loss / 100 * equity)
            trades_ok = daily_trades < cfg.max_daily_trades

            if daily_ok and trades_ok:

                # LONG: after sweep low + displacement, enter on FVG fill
                if sweep_low_detected and disp_detected and (i - disp_bar) >= 1 and (i - disp_bar) <= 15:
                    # Find the most recent bullish FVG created during/after displacement
                    best_fvg = None
                    for fvg in reversed(active_bull_fvgs):
                        if fvg.bar >= sweep_bar and not fvg.filled:
                            best_fvg = fvg
                            break

                    if best_fvg is not None:
                        # Check if price is pulling back into FVG
                        fvg_mid = (best_fvg.top + best_fvg.bot) / 2
                        if l[i] <= best_fvg.top and c[i] >= best_fvg.bot and bullish[i]:
                            entry = c[i]
                            sl = min(sweep_level, best_fvg.bot) - atr[i] * cfg.sl_buffer_atr
                            sl_dist = entry - sl

                            if sl_dist > 0 and sl_dist <= atr[i] * cfg.max_sl_atr:
                                tp1 = entry + sl_dist * cfg.tp1_rr
                                tp2 = entry + sl_dist * cfg.tp2_rr
                                size = equity * cfg.position_pct / 100

                                current_trade = Trade('long', entry, i,
                                    str(pd.Timestamp(times[i])), sl, tp1, tp2, size)
                                daily_trades += 1
                                sweep_low_detected = False
                                disp_detected = False

                    elif not cfg.require_sweep or not cfg.entry_limit_in_fvg:
                        # Fallback: enter after displacement without FVG fill (less ideal)
                        pass

                # SHORT: after sweep high + displacement, enter on FVG fill
                elif sweep_high_detected and disp_detected and (i - disp_bar) >= 1 and (i - disp_bar) <= 15:
                    best_fvg = None
                    for fvg in reversed(active_bear_fvgs):
                        if fvg.bar >= sweep_bar and not fvg.filled:
                            best_fvg = fvg
                            break

                    if best_fvg is not None:
                        if h[i] >= best_fvg.bot and c[i] <= best_fvg.top and bearish[i]:
                            entry = c[i]
                            sl = max(sweep_level, best_fvg.top) + atr[i] * cfg.sl_buffer_atr
                            sl_dist = sl - entry

                            if sl_dist > 0 and sl_dist <= atr[i] * cfg.max_sl_atr:
                                tp1 = entry - sl_dist * cfg.tp1_rr
                                tp2 = entry - sl_dist * cfg.tp2_rr
                                size = equity * cfg.position_pct / 100

                                current_trade = Trade('short', entry, i,
                                    str(pd.Timestamp(times[i])), sl, tp1, tp2, size)
                                daily_trades += 1
                                sweep_high_detected = False
                                disp_detected = False

    # Close remaining
    if current_trade is not None:
        t = current_trade
        ep = c[-1]
        if t.direction == 'long':
            pnl = (ep - t.entry_price) / t.entry_price * t.size
        else:
            pnl = (t.entry_price - ep) / t.entry_price * t.size
        pnl -= t.size * cfg.commission / 100 * 2
        t.pnl = pnl
        t.exit_price = ep
        t.exit_reason = "End"
        trades.append(t)
        equity += pnl

    return _analyze(trades, cfg)


def _calc_pnl(t, exit_price, cfg, is_sl=False):
    if t.direction == 'long':
        if not t.tp1_hit:
            pnl = (exit_price - t.entry_price) / t.entry_price * t.size
        else:
            rem = t.size * (1 - cfg.tp1_pct / 100)
            pnl = t.pnl + (exit_price - t.entry_price) / t.entry_price * rem
    else:
        if not t.tp1_hit:
            pnl = (t.entry_price - exit_price) / t.entry_price * t.size
        else:
            rem = t.size * (1 - cfg.tp1_pct / 100)
            pnl = t.pnl + (t.entry_price - exit_price) / t.entry_price * rem
    pnl -= t.size * cfg.commission / 100 * 2
    return pnl


def _analyze(trades, cfg):
    if not trades:
        return {"total_trades": 0, "error": "No trades"}

    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_pnl = sum(pnls)
    wr = len(wins) / len(pnls) * 100
    pf = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else 999
    avg_w = np.mean(wins) if wins else 0
    avg_l = np.mean(losses) if losses else 0

    peak = cfg.initial_capital
    mdd = 0
    mdd_pct = 0
    eq = cfg.initial_capital
    for p in pnls:
        eq += p
        peak = max(peak, eq)
        dd = peak - eq
        ddp = dd / peak * 100 if peak > 0 else 0
        mdd = max(mdd, dd)
        mdd_pct = max(mdd_pct, ddp)

    final = cfg.initial_capital + total_pnl
    ret = (final / cfg.initial_capital - 1) * 100

    longs = sum(1 for t in trades if t.direction == 'long')
    shorts = sum(1 for t in trades if t.direction == 'short')

    exits = {}
    for t in trades:
        exits[t.exit_reason] = exits.get(t.exit_reason, 0) + 1

    # Streaks
    max_cw = max_cl = cw = cl = 0
    for p in pnls:
        if p > 0:
            cw += 1; cl = 0; max_cw = max(max_cw, cw)
        else:
            cl += 1; cw = 0; max_cl = max(max_cl, cl)

    return {
        "total_trades": len(trades), "longs": longs, "shorts": shorts,
        "win_rate": wr, "profit_factor": pf,
        "total_pnl": total_pnl, "return_pct": ret, "final_equity": final,
        "avg_win": avg_w, "avg_loss": avg_l,
        "max_dd": mdd, "max_dd_pct": mdd_pct,
        "max_consec_wins": max_cw, "max_consec_losses": max_cl,
        "exits": exits, "trades": trades,
    }


def show(r, name="", cfg=None):
    if r['total_trades'] == 0:
        print(f"  {name}: No trades")
        return
    print(f"  {name}: Trades={r['total_trades']} (L:{r['longs']}/S:{r['shorts']}), "
          f"WR={r['win_rate']:.1f}%, PF={r['profit_factor']:.2f}, "
          f"Ret={r['return_pct']:.1f}%, DD={r['max_dd_pct']:.1f}%, "
          f"Final=${r['final_equity']:.2f}, "
          f"AvgW=${r['avg_win']:.4f}, AvgL=${r['avg_loss']:.4f}")
    if r.get('exits'):
        exits_str = ", ".join(f"{k}:{v}" for k,v in sorted(r['exits'].items()))
        print(f"         Exits: {exits_str}")


if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} candles\n")

    tests = [
        ("Default", Config()),
        ("Low disp", Config(disp_atr_mult=1.0)),
        ("High RR", Config(tp1_rr=3.0, tp2_rr=6.0)),
        ("No session", Config(use_session=False)),
        ("Tight trail", Config(trail_atr=1.0)),
        ("Wide trail", Config(trail_atr=2.0)),
        ("Swing5", Config(swing_len=5)),
        ("Swing15", Config(swing_len=15)),
        ("Swing20", Config(swing_len=20)),
        ("TP1_60%", Config(tp1_pct=60)),
        ("Low disp + High RR", Config(disp_atr_mult=1.0, tp1_rr=3.0, tp2_rr=6.0)),
        ("Low disp + swing5", Config(disp_atr_mult=1.0, swing_len=5)),
        ("Low disp + swing5 + HRR", Config(disp_atr_mult=1.0, swing_len=5, tp1_rr=3.0, tp2_rr=6.0)),
        ("Best combo 1", Config(disp_atr_mult=1.0, swing_len=5, tp1_rr=2.5, tp2_rr=5.0, trail_atr=1.0, tp1_pct=60)),
        ("Best combo 2", Config(disp_atr_mult=1.2, swing_len=7, tp1_rr=2.0, tp2_rr=5.0, trail_atr=1.2)),
        ("Max SL 2", Config(max_sl_atr=2.0, disp_atr_mult=1.0, swing_len=5)),
        ("EMA100", Config(ema_len=100, disp_atr_mult=1.0, swing_len=5)),
        ("FVG 0.05", Config(fvg_min_pct=0.05, disp_atr_mult=1.0, swing_len=5)),
        ("SL buf 0.5", Config(sl_buffer_atr=0.5, disp_atr_mult=1.0, swing_len=5)),
    ]

    for name, cfg in tests:
        r = run(df.copy(), cfg)
        show(r, name, cfg)
