#!/usr/bin/env python3
"""
Backtest engine for SMC BTC 15m Strategy
Mirrors Pine Script logic for validation on historical CSV data.
"""

import pandas as pd
import numpy as np
import glob
import os
from dataclasses import dataclass, field
from typing import Optional
import warnings
warnings.filterwarnings('ignore')


@dataclass
class Trade:
    direction: str  # 'long' or 'short'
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
    confluence_score: int = 0


@dataclass
class Config:
    initial_capital: float = 100.0
    risk_pct: float = 2.0
    commission: float = 0.04  # percent
    sl_atr_mult: float = 1.5
    tp1_ratio: float = 1.5
    tp2_ratio: float = 3.0
    tp1_close_pct: float = 50.0
    trail_atr_mult: float = 1.0
    use_trail: bool = True
    ms_length: int = 20
    ob_lookback: int = 20
    ob_max_age: int = 100
    fvg_min_size_pct: float = 0.15
    fvg_max_age: int = 50
    liq_swing_len: int = 30
    liq_sweep_atr: float = 0.3
    ema_fast: int = 21
    ema_slow: int = 50
    rsi_len: int = 14
    vol_mult: float = 1.2
    min_confluence: int = 3
    max_daily_trades: int = 6
    max_daily_loss_pct: float = 6.0
    use_session_filter: bool = True
    london_start: int = 7
    london_end: int = 16
    ny_start: int = 12
    ny_end: int = 21
    position_size_pct: float = 95.0


def load_data(data_dir: str) -> pd.DataFrame:
    """Load all CSV files and concatenate."""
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
    """Compute all indicators needed for the strategy."""
    # ATR
    df['tr'] = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        )
    )
    df['atr'] = df['tr'].rolling(14).mean()

    # EMAs
    df['ema_fast'] = df['close'].ewm(span=cfg.ema_fast, adjust=False).mean()
    df['ema_slow'] = df['close'].ewm(span=cfg.ema_slow, adjust=False).mean()
    df['bull_trend'] = df['ema_fast'] > df['ema_slow']

    # RSI
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(cfg.rsi_len).mean()
    loss = (-delta.clip(upper=0)).rolling(cfg.rsi_len).mean()
    rs = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Volume
    df['vol_sma'] = df['volume'].rolling(20).mean()
    df['vol_spike'] = df['volume'] > df['vol_sma'] * cfg.vol_mult

    # Session (UTC hour)
    df['hour_utc'] = df['open_time'].dt.hour
    df['in_london'] = (df['hour_utc'] >= cfg.london_start) & (df['hour_utc'] < cfg.london_end)
    df['in_ny'] = (df['hour_utc'] >= cfg.ny_start) & (df['hour_utc'] < cfg.ny_end)
    df['in_session'] = ~cfg.use_session_filter | df['in_london'] | df['in_ny']

    # Day identifier for daily limits
    df['day'] = df['open_time'].dt.date

    # Candle properties
    df['body'] = abs(df['close'] - df['open'])
    df['is_bullish'] = df['close'] > df['open']
    df['is_bearish'] = df['close'] < df['open']

    # FVG
    df['bull_fvg_size'] = df['low'] - df['high'].shift(2)
    df['bear_fvg_size'] = df['low'].shift(2) - df['high']
    df['bull_fvg'] = (df['bull_fvg_size'] > 0) & ((df['bull_fvg_size'] / df['close'] * 100) >= cfg.fvg_min_size_pct)
    df['bear_fvg'] = (df['bear_fvg_size'] > 0) & ((df['bear_fvg_size'] / df['close'] * 100) >= cfg.fvg_min_size_pct)

    # Impulse candles
    df['impulse_bull'] = ((df['close'] - df['open']) > df['atr'] * 1.0) & df['is_bullish']
    df['impulse_bear'] = ((df['open'] - df['close']) > df['atr'] * 1.0) & df['is_bearish']

    return df


def find_swing_points(df: pd.DataFrame, length: int):
    """Find swing highs and lows using pivot logic."""
    highs = np.full(len(df), np.nan)
    lows = np.full(len(df), np.nan)

    for i in range(length, len(df) - length):
        # Swing high
        is_high = True
        for j in range(1, length + 1):
            if df['high'].iloc[i] <= df['high'].iloc[i - j] or df['high'].iloc[i] <= df['high'].iloc[i + j]:
                is_high = False
                break
        if is_high:
            highs[i] = df['high'].iloc[i]

        # Swing low
        is_low = True
        for j in range(1, length + 1):
            if df['low'].iloc[i] >= df['low'].iloc[i - j] or df['low'].iloc[i] >= df['low'].iloc[i + j]:
                is_low = False
                break
        if is_low:
            lows[i] = df['low'].iloc[i]

    return highs, lows


def run_backtest(df: pd.DataFrame, cfg: Config) -> dict:
    """Run the full backtest."""
    df = compute_indicators(df, cfg)

    # Find swing points for market structure
    swing_highs, swing_lows = find_swing_points(df, cfg.ms_length)

    # Find swing points for liquidity
    liq_highs, liq_lows = find_swing_points(df, cfg.liq_swing_len)

    equity = cfg.initial_capital
    max_equity = equity
    trades: list[Trade] = []
    equity_curve = []

    # State variables
    last_swing_high = np.nan
    last_swing_low = np.nan
    ms_direction = 0
    current_trade: Optional[Trade] = None
    daily_trades = 0
    daily_pnl = 0.0
    current_day = None

    # Order block tracking
    bull_ob_top = np.nan
    bull_ob_bot = np.nan
    bull_ob_bar = -999
    bear_ob_top = np.nan
    bear_ob_bot = np.nan
    bear_ob_bar = -999

    # FVG tracking
    bull_fvg_top = np.nan
    bull_fvg_bot = np.nan
    bull_fvg_bar = -999
    bear_fvg_top = np.nan
    bear_fvg_bot = np.nan
    bear_fvg_bar = -999

    # Liquidity tracking
    liq_high_level = np.nan
    liq_low_level = np.nan

    start_idx = max(cfg.ms_length + cfg.liq_swing_len, 60)

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        atr_val = row['atr']

        if pd.isna(atr_val) or atr_val == 0:
            equity_curve.append(equity)
            continue

        # Daily reset
        day = row['day']
        if day != current_day:
            daily_trades = 0
            daily_pnl = 0.0
            current_day = day

        # Update swing points
        if not np.isnan(swing_highs[i]):
            last_swing_high = swing_highs[i]
        if not np.isnan(swing_lows[i]):
            last_swing_low = swing_lows[i]

        # Update liquidity levels
        if not np.isnan(liq_highs[i]):
            liq_high_level = liq_highs[i]
        if not np.isnan(liq_lows[i]):
            liq_low_level = liq_lows[i]

        # Market structure
        bos_up = False
        bos_dn = False
        choch_up = False
        choch_dn = False

        if not np.isnan(last_swing_high) and row['close'] > last_swing_high:
            prev_close = df.iloc[i - 1]['close'] if i > 0 else 0
            if prev_close <= last_swing_high:
                if ms_direction == 1:
                    bos_up = True
                else:
                    choch_up = True
                ms_direction = 1

        if not np.isnan(last_swing_low) and row['close'] < last_swing_low:
            prev_close = df.iloc[i - 1]['close'] if i > 0 else float('inf')
            if prev_close >= last_swing_low:
                if ms_direction == -1:
                    bos_dn = True
                else:
                    choch_dn = True
                ms_direction = -1

        # Order blocks
        if row.get('impulse_bull', False):
            for j in range(1, min(cfg.ob_lookback + 1, i + 1)):
                prev = df.iloc[i - j]
                if prev['is_bearish']:
                    bull_ob_top = max(prev['open'], prev['close'])
                    bull_ob_bot = min(prev['open'], prev['close'])
                    bull_ob_bar = i - j
                    break

        if row.get('impulse_bear', False):
            for j in range(1, min(cfg.ob_lookback + 1, i + 1)):
                prev = df.iloc[i - j]
                if prev['is_bullish']:
                    bear_ob_top = max(prev['open'], prev['close'])
                    bear_ob_bot = min(prev['open'], prev['close'])
                    bear_ob_bar = i - j
                    break

        # OB expiration
        bull_ob_active = not np.isnan(bull_ob_top) and (i - bull_ob_bar <= cfg.ob_max_age) and row['low'] >= bull_ob_bot
        bear_ob_active = not np.isnan(bear_ob_top) and (i - bear_ob_bar <= cfg.ob_max_age) and row['high'] <= bear_ob_top

        if not bull_ob_active:
            bull_ob_top = np.nan
        if not bear_ob_active:
            bear_ob_top = np.nan

        # Price in OB
        price_in_bull_ob = bull_ob_active and row['low'] <= bull_ob_top and row['close'] >= bull_ob_bot
        price_in_bear_ob = bear_ob_active and row['high'] >= bear_ob_bot and row['close'] <= bear_ob_top

        # FVG tracking
        if i >= 2 and row.get('bull_fvg', False):
            bull_fvg_top = row['low']
            bull_fvg_bot = df.iloc[i - 2]['high']
            bull_fvg_bar = i

        if i >= 2 and row.get('bear_fvg', False):
            bear_fvg_top = df.iloc[i - 2]['low']
            bear_fvg_bot = row['high']
            bear_fvg_bar = i

        bull_fvg_active = not np.isnan(bull_fvg_top) and (i - bull_fvg_bar <= cfg.fvg_max_age)
        bear_fvg_active = not np.isnan(bear_fvg_top) and (i - bear_fvg_bar <= cfg.fvg_max_age)

        if bull_fvg_active and row['low'] < bull_fvg_bot:
            bull_fvg_active = False
            bull_fvg_top = np.nan
        if bear_fvg_active and row['high'] > bear_fvg_top:
            bear_fvg_active = False
            bear_fvg_top = np.nan

        price_in_bull_fvg = bull_fvg_active and row['low'] <= bull_fvg_top and row['close'] >= bull_fvg_bot
        price_in_bear_fvg = bear_fvg_active and row['high'] >= bear_fvg_bot and row['close'] <= bear_fvg_top

        # Liquidity sweeps
        sweep_low = (not np.isnan(liq_low_level) and
                     row['low'] < liq_low_level and
                     row['close'] > liq_low_level and
                     (liq_low_level - row['low']) > atr_val * cfg.liq_sweep_atr)

        sweep_high = (not np.isnan(liq_high_level) and
                      row['high'] > liq_high_level and
                      row['close'] < liq_high_level and
                      (row['high'] - liq_high_level) > atr_val * cfg.liq_sweep_atr)

        # Confluence scoring
        long_score = 0
        long_score += 2 if (bos_up or choch_up) else 0
        long_score += 1 if price_in_bull_ob else 0
        long_score += 1 if price_in_bull_fvg else 0
        long_score += 2 if sweep_low else 0
        long_score += 1 if row['bull_trend'] else 0
        long_score += 1 if row['vol_spike'] else 0
        long_score += 1 if row['rsi'] < 40 else 0

        short_score = 0
        short_score += 2 if (bos_dn or choch_dn) else 0
        short_score += 1 if price_in_bear_ob else 0
        short_score += 1 if price_in_bear_fvg else 0
        short_score += 2 if sweep_high else 0
        short_score += 1 if (not row['bull_trend']) else 0
        short_score += 1 if row['vol_spike'] else 0
        short_score += 1 if row['rsi'] > 60 else 0

        # Manage existing trade
        if current_trade is not None:
            t = current_trade
            if t.direction == 'long':
                # Check SL
                if row['low'] <= t.sl:
                    exit_price = t.sl
                    if not t.tp1_hit:
                        pnl = (exit_price - t.entry_price) / t.entry_price * t.size
                    else:
                        remaining = t.size * (1 - cfg.tp1_close_pct / 100)
                        pnl = t.pnl + (exit_price - t.entry_price) / t.entry_price * remaining
                    commission = t.size * cfg.commission / 100 * 2
                    pnl -= commission
                    t.exit_price = exit_price
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "SL" if not t.tp1_hit else "Trail SL"
                    trades.append(t)
                    equity += pnl
                    daily_pnl += pnl
                    current_trade = None
                # Check TP1
                elif not t.tp1_hit and row['high'] >= t.tp1:
                    partial_size = t.size * cfg.tp1_close_pct / 100
                    partial_pnl = (t.tp1 - t.entry_price) / t.entry_price * partial_size
                    t.tp1_hit = True
                    t.pnl = partial_pnl
                    if cfg.use_trail:
                        t.sl = t.entry_price  # Move SL to break-even
                # Check TP2
                elif t.tp1_hit and row['high'] >= t.tp2:
                    remaining = t.size * (1 - cfg.tp1_close_pct / 100)
                    pnl = t.pnl + (t.tp2 - t.entry_price) / t.entry_price * remaining
                    commission = t.size * cfg.commission / 100 * 2
                    pnl -= commission
                    t.exit_price = t.tp2
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "TP2"
                    trades.append(t)
                    equity += pnl
                    daily_pnl += pnl
                    current_trade = None

            elif t.direction == 'short':
                if row['high'] >= t.sl:
                    exit_price = t.sl
                    if not t.tp1_hit:
                        pnl = (t.entry_price - exit_price) / t.entry_price * t.size
                    else:
                        remaining = t.size * (1 - cfg.tp1_close_pct / 100)
                        pnl = t.pnl + (t.entry_price - exit_price) / t.entry_price * remaining
                    commission = t.size * cfg.commission / 100 * 2
                    pnl -= commission
                    t.exit_price = exit_price
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "SL" if not t.tp1_hit else "Trail SL"
                    trades.append(t)
                    equity += pnl
                    daily_pnl += pnl
                    current_trade = None
                elif not t.tp1_hit and row['low'] <= t.tp1:
                    partial_size = t.size * cfg.tp1_close_pct / 100
                    partial_pnl = (t.entry_price - t.tp1) / t.entry_price * partial_size
                    t.tp1_hit = True
                    t.pnl = partial_pnl
                    if cfg.use_trail:
                        t.sl = t.entry_price
                elif t.tp1_hit and row['low'] <= t.tp2:
                    remaining = t.size * (1 - cfg.tp1_close_pct / 100)
                    pnl = t.pnl + (t.entry_price - t.tp2) / t.entry_price * remaining
                    commission = t.size * cfg.commission / 100 * 2
                    pnl -= commission
                    t.exit_price = t.tp2
                    t.exit_bar = i
                    t.pnl = pnl
                    t.exit_reason = "TP2"
                    trades.append(t)
                    equity += pnl
                    daily_pnl += pnl
                    current_trade = None

        # Entry logic
        if current_trade is None:
            daily_loss_ok = daily_pnl > -(cfg.max_daily_loss_pct / 100 * equity)
            daily_trades_ok = daily_trades < cfg.max_daily_trades
            in_session = row['in_session']

            if daily_loss_ok and daily_trades_ok and in_session:
                if long_score >= cfg.min_confluence:
                    entry = row['close']
                    sl = entry - atr_val * cfg.sl_atr_mult
                    sl_dist = entry - sl
                    tp1 = entry + sl_dist * cfg.tp1_ratio
                    tp2 = entry + sl_dist * cfg.tp2_ratio
                    size = equity * cfg.position_size_pct / 100
                    current_trade = Trade('long', entry, i, sl, tp1, tp2, size,
                                          confluence_score=long_score)
                    daily_trades += 1

                elif short_score >= cfg.min_confluence:
                    entry = row['close']
                    sl = entry + atr_val * cfg.sl_atr_mult
                    sl_dist = sl - entry
                    tp1 = entry - sl_dist * cfg.tp1_ratio
                    tp2 = entry - sl_dist * cfg.tp2_ratio
                    size = equity * cfg.position_size_pct / 100
                    current_trade = Trade('short', entry, i, sl, tp1, tp2, size,
                                          confluence_score=short_score)
                    daily_trades += 1

        max_equity = max(max_equity, equity)
        equity_curve.append(equity)

    # Close any remaining trade at last price
    if current_trade is not None:
        t = current_trade
        exit_price = df.iloc[-1]['close']
        if t.direction == 'long':
            pnl = (exit_price - t.entry_price) / t.entry_price * t.size
        else:
            pnl = (t.entry_price - exit_price) / t.entry_price * t.size
        commission = t.size * cfg.commission / 100 * 2
        pnl -= commission
        t.exit_price = exit_price
        t.pnl = pnl
        t.exit_reason = "End"
        trades.append(t)
        equity += pnl

    return analyze_results(trades, equity_curve, cfg)


def analyze_results(trades: list[Trade], equity_curve: list, cfg: Config) -> dict:
    """Analyze backtest results."""
    if not trades:
        return {"error": "No trades executed"}

    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_pnl = sum(pnls)
    win_rate = len(wins) / len(pnls) * 100 if pnls else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    profit_factor = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else float('inf')

    # Max drawdown
    peak = cfg.initial_capital
    max_dd = 0
    max_dd_pct = 0
    running = cfg.initial_capital
    for pnl in pnls:
        running += pnl
        peak = max(peak, running)
        dd = peak - running
        dd_pct = dd / peak * 100
        max_dd = max(max_dd, dd)
        max_dd_pct = max(max_dd_pct, dd_pct)

    final_equity = cfg.initial_capital + total_pnl
    total_return = (final_equity / cfg.initial_capital - 1) * 100

    # Monthly breakdown
    longs = [t for t in trades if t.direction == 'long']
    shorts = [t for t in trades if t.direction == 'short']

    # Consecutive wins/losses
    max_consec_wins = 0
    max_consec_losses = 0
    consec_w = 0
    consec_l = 0
    for p in pnls:
        if p > 0:
            consec_w += 1
            consec_l = 0
            max_consec_wins = max(max_consec_wins, consec_w)
        else:
            consec_l += 1
            consec_w = 0
            max_consec_losses = max(max_consec_losses, consec_l)

    # Exit reasons
    exit_reasons = {}
    for t in trades:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    # Avg confluence score
    avg_confluence = np.mean([t.confluence_score for t in trades])

    return {
        "total_trades": len(trades),
        "long_trades": len(longs),
        "short_trades": len(shorts),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "total_pnl": total_pnl,
        "total_return_pct": total_return,
        "final_equity": final_equity,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "max_drawdown": max_dd,
        "max_drawdown_pct": max_dd_pct,
        "max_consec_wins": max_consec_wins,
        "max_consec_losses": max_consec_losses,
        "avg_confluence": avg_confluence,
        "exit_reasons": exit_reasons,
        "trades": trades,
    }


def print_results(results: dict, cfg: Config):
    """Pretty print results."""
    if "error" in results:
        print(f"Error: {results['error']}")
        return

    print("=" * 60)
    print("  SMC BTC 15m Strategy - Backtest Results")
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
    print(f"  Avg Win:            ${results['avg_win']:.2f}")
    print(f"  Avg Loss:           ${results['avg_loss']:.2f}")
    print("-" * 60)
    print(f"  Max Drawdown:       ${results['max_drawdown']:.2f} ({results['max_drawdown_pct']:.1f}%)")
    print(f"  Max Consec Wins:    {results['max_consec_wins']}")
    print(f"  Max Consec Losses:  {results['max_consec_losses']}")
    print(f"  Avg Confluence:     {results['avg_confluence']:.1f}")
    print("-" * 60)
    print("  Exit Reasons:")
    for reason, count in sorted(results['exit_reasons'].items()):
        print(f"    {reason}: {count}")
    print("=" * 60)

    # Yearly breakdown
    if results['trades']:
        print("\n  Yearly Breakdown:")
        print("-" * 60)
        yearly = {}
        for t in results['trades']:
            # Use entry bar to get approximate year
            year = "Unknown"
            yearly.setdefault(year, []).append(t.pnl)

        # Simple approach: just show overall stats
        wins = [t for t in results['trades'] if t.pnl > 0]
        losses_t = [t for t in results['trades'] if t.pnl <= 0]
        print(f"  Winning trades avg PnL:  ${np.mean([t.pnl for t in wins]):.2f}" if wins else "")
        print(f"  Losing trades avg PnL:   ${np.mean([t.pnl for t in losses_t]):.2f}" if losses_t else "")


if __name__ == "__main__":
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else '/home/user/btc15v2'
    print("Loading data...")
    df = load_data(data_dir)
    print(f"Loaded {len(df)} candles from {df['open_time'].iloc[0]} to {df['open_time'].iloc[-1]}")

    cfg = Config()
    print("Running backtest...")
    results = run_backtest(df, cfg)
    print_results(results, cfg)
