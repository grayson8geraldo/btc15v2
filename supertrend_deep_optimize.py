#!/usr/bin/env python3
"""
Deep optimization round 2.
Starting from best IS params: ST(25,4) + ADX>30 + EMA200 + 50% pos.
Adding: session filter, time-stop, confirmation candle, position sizing.
"""

from supertrend_backtest import (load_data, calc_supertrend, calc_ema, calc_adx,
                                  calc_atr, calc_rsi, calc_bbw, calc_volume_sma,
                                  Config, Trade, analyze, show, show_trade_analysis)
import numpy as np
import pandas as pd
from typing import Optional, List
from dataclasses import dataclass


@dataclass
class ConfigV2:
    # Supertrend
    st_atr_period: int = 25
    st_factor: float = 4.0
    # Filters
    ema_period: int = 200
    adx_period: int = 14
    adx_threshold: float = 30.0
    # Session
    use_session: bool = False
    session_start: int = 8
    session_end: int = 20
    # Confirmation: require N consecutive candles in direction after flip
    confirm_candles: int = 0
    # Time-based stop: exit if trade hasn't moved X ATR in favor after N bars
    use_time_stop: bool = False
    time_stop_bars: int = 20
    time_stop_min_profit_atr: float = 0.5
    # Volatility position sizing: reduce size when ATR is high
    use_vol_sizing: bool = False
    vol_sizing_target_risk_pct: float = 1.0  # target risk as % of equity
    # Fixed position
    position_pct: float = 50.0
    # Risk
    commission: float = 0.04
    initial_capital: float = 100.0
    # Re-entry: if filtered out, can re-enter if still in ST direction within N bars
    use_reentry: bool = False
    reentry_window: int = 10
    # SL
    use_sl: bool = False
    sl_atr_mult: float = 2.0


def backtest_v2(df, cfg=None):
    if cfg is None:
        cfg = ConfigV2()

    n = len(df)
    o = df['open'].values
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    v = df['volume'].values
    times = df['open_time'].values
    hours = df['open_time'].dt.hour.values

    st, st_dir, st_upper, st_lower, atr = calc_supertrend(h, l, c, cfg.st_atr_period, cfg.st_factor)
    ema = calc_ema(c, cfg.ema_period)
    adx, _, _ = calc_adx(h, l, c, cfg.adx_period)

    equity = cfg.initial_capital
    trades: List[Trade] = []
    current: Optional[Trade] = None
    equity_curve = [equity]

    # Track pending signals (for confirmation and re-entry)
    pending_dir = 0  # 1=pending long, -1=pending short
    pending_bar = 0
    confirm_count = 0

    # Track missed signals for re-entry
    last_flip_dir = 0
    last_flip_bar = 0

    start = max(cfg.ema_period, cfg.adx_period * 2, cfg.st_atr_period) + 10

    for i in range(start, n):
        if np.isnan(atr[i]) or atr[i] == 0 or np.isnan(adx[i]):
            equity_curve.append(equity)
            continue

        flip_long = st_dir[i] == 1 and st_dir[i-1] == -1
        flip_short = st_dir[i] == -1 and st_dir[i-1] == 1

        # Track flips for re-entry
        if flip_long:
            last_flip_dir = 1
            last_flip_bar = i
        elif flip_short:
            last_flip_dir = -1
            last_flip_bar = i

        # --- Filters ---
        ema_ok_long = c[i] > ema[i]
        ema_ok_short = c[i] < ema[i]
        adx_ok = adx[i] >= cfg.adx_threshold
        session_ok = True
        if cfg.use_session:
            session_ok = cfg.session_start <= hours[i] < cfg.session_end

        # --- Confirmation candles ---
        if cfg.confirm_candles > 0:
            if flip_long and ema_ok_long and adx_ok:
                pending_dir = 1
                pending_bar = i
                confirm_count = 0
            elif flip_short and ema_ok_short and adx_ok:
                pending_dir = -1
                pending_bar = i
                confirm_count = 0

            if pending_dir == 1 and i > pending_bar:
                if c[i] > c[i-1]:
                    confirm_count += 1
                else:
                    confirm_count = 0
                if confirm_count < cfg.confirm_candles:
                    flip_long = False
                else:
                    flip_long = True
                    pending_dir = 0
                if i - pending_bar > cfg.confirm_candles + 3:
                    pending_dir = 0  # timeout

            elif pending_dir == -1 and i > pending_bar:
                if c[i] < c[i-1]:
                    confirm_count += 1
                else:
                    confirm_count = 0
                if confirm_count < cfg.confirm_candles:
                    flip_short = False
                else:
                    flip_short = True
                    pending_dir = 0
                if i - pending_bar > cfg.confirm_candles + 3:
                    pending_dir = 0

        # Final entry conditions
        enter_long = flip_long and ema_ok_long and adx_ok and session_ok
        enter_short = flip_short and ema_ok_short and adx_ok and session_ok

        # Re-entry logic
        if cfg.use_reentry and not enter_long and not enter_short and current is None:
            if last_flip_dir == 1 and (i - last_flip_bar) <= cfg.reentry_window:
                if st_dir[i] == 1 and ema_ok_long and adx_ok and session_ok:
                    # Was filtered before (e.g. session), but conditions now met
                    if not any(t.entry_bar == last_flip_bar for t in trades):
                        enter_long = True
            elif last_flip_dir == -1 and (i - last_flip_bar) <= cfg.reentry_window:
                if st_dir[i] == -1 and ema_ok_short and adx_ok and session_ok:
                    if not any(t.entry_bar == last_flip_bar for t in trades):
                        enter_short = True

        # --- Manage open trade ---
        if current is not None:
            t = current
            closed = False
            exit_price = 0
            exit_reason = ""

            if t.direction == 'long':
                # SL check
                if cfg.use_sl and t.sl > 0 and l[i] <= t.sl:
                    exit_price = t.sl
                    exit_reason = "SL"
                    closed = True
                # ST flip exit
                elif st_dir[i] == -1 and st_dir[i-1] == 1:
                    exit_price = c[i]
                    exit_reason = "ST_flip"
                    closed = True
                # Time stop
                elif cfg.use_time_stop and (i - t.entry_bar) >= cfg.time_stop_bars:
                    profit_in_atr = (c[i] - t.entry_price) / atr[i]
                    if profit_in_atr < cfg.time_stop_min_profit_atr:
                        exit_price = c[i]
                        exit_reason = "Time_stop"
                        closed = True

            elif t.direction == 'short':
                if cfg.use_sl and t.sl > 0 and h[i] >= t.sl:
                    exit_price = t.sl
                    exit_reason = "SL"
                    closed = True
                elif st_dir[i] == 1 and st_dir[i-1] == -1:
                    exit_price = c[i]
                    exit_reason = "ST_flip"
                    closed = True
                elif cfg.use_time_stop and (i - t.entry_bar) >= cfg.time_stop_bars:
                    profit_in_atr = (t.entry_price - c[i]) / atr[i]
                    if profit_in_atr < cfg.time_stop_min_profit_atr:
                        exit_price = c[i]
                        exit_reason = "Time_stop"
                        closed = True

            if closed:
                pnl = _calc_trade_pnl(t, exit_price, cfg)
                t.exit_price = exit_price
                t.exit_bar = i
                t.exit_time = times[i]
                t.pnl = pnl
                t.exit_reason = exit_reason
                t.bars_held = i - t.entry_bar
                trades.append(t)
                equity += pnl
                current = None

        # --- Entry ---
        if current is None and equity > 1.0:
            if enter_long or enter_short:
                direction = 'long' if enter_long else 'short'
                entry = c[i]

                # Position sizing
                if cfg.use_vol_sizing:
                    # Risk-based: size = (equity * target_risk%) / (atr * sl_mult)
                    sl_dist = atr[i] * cfg.sl_atr_mult if cfg.use_sl else atr[i] * 2
                    risk_per_unit = sl_dist / entry
                    target_risk = cfg.vol_sizing_target_risk_pct / 100
                    size = equity * target_risk / risk_per_unit if risk_per_unit > 0 else equity * cfg.position_pct / 100
                    size = min(size, equity * cfg.position_pct / 100)  # cap
                else:
                    size = equity * cfg.position_pct / 100

                sl = 0
                if cfg.use_sl:
                    sl = entry - atr[i] * cfg.sl_atr_mult if direction == 'long' else entry + atr[i] * cfg.sl_atr_mult

                current = Trade(direction, entry, i, times[i], sl=sl, size=size)

        if equity < 0:
            equity = 0
        equity_curve.append(equity)

    # Close remaining
    if current is not None:
        t = current
        ep = c[-1]
        pnl = _calc_trade_pnl(t, ep, cfg)
        t.pnl = pnl
        t.exit_price = ep
        t.exit_reason = "End"
        t.exit_bar = n - 1
        t.bars_held = t.exit_bar - t.entry_bar
        trades.append(t)
        equity += pnl

    return analyze(trades, equity_curve, Config(initial_capital=cfg.initial_capital))


def _calc_trade_pnl(t, exit_price, cfg):
    if t.direction == 'long':
        pnl = (exit_price - t.entry_price) / t.entry_price * t.size
    else:
        pnl = (t.entry_price - exit_price) / t.entry_price * t.size
    comm = t.size * cfg.commission / 100 * 2
    return pnl - comm


def score(r):
    if r.get('total_trades', 0) < 15:
        return -999
    ret = r['return_pct']
    dd = max(r['max_dd_pct'], 1)
    pf = r['profit_factor']
    trade_bonus = min(r['total_trades'] / 50, 1) * 3
    return ret / dd * 10 + (pf - 1) * 50 + trade_bonus


def main():
    print("Loading data...")
    df = load_data()
    df_is = df[df['open_time'] < '2025-01-01'].reset_index(drop=True)
    df_oos = df[df['open_time'] >= '2025-01-01'].reset_index(drop=True)
    print(f"IS: {len(df_is)} candles, OOS: {len(df_oos)} candles\n")

    # Baseline v2
    base = ConfigV2()
    r_base = backtest_v2(df_is, base)
    print("Baseline (ST25/4 + ADX30 + EMA200 + 50%):")
    show(r_base, "IS")

    print(f"\n{'='*70}")
    print("ROUND 2: Deep optimization")
    print(f"{'='*70}\n")

    best_score = score(r_base)
    best_cfg = base
    best_r = r_base
    best_name = "Baseline"

    tests = [
        # Session filters
        ("Sess 8-20", ConfigV2(use_session=True, session_start=8, session_end=20)),
        ("Sess 7-21", ConfigV2(use_session=True, session_start=7, session_end=21)),
        ("Sess 8-22", ConfigV2(use_session=True, session_start=8, session_end=22)),
        ("Sess 6-22", ConfigV2(use_session=True, session_start=6, session_end=22)),

        # Session + re-entry
        ("Sess8-20+reentry5", ConfigV2(use_session=True, session_start=8, session_end=20,
                                        use_reentry=True, reentry_window=5)),
        ("Sess8-20+reentry10", ConfigV2(use_session=True, session_start=8, session_end=20,
                                         use_reentry=True, reentry_window=10)),

        # Time stop
        ("TS 20/0.5", ConfigV2(use_time_stop=True, time_stop_bars=20, time_stop_min_profit_atr=0.5)),
        ("TS 30/0.5", ConfigV2(use_time_stop=True, time_stop_bars=30, time_stop_min_profit_atr=0.5)),
        ("TS 15/0.3", ConfigV2(use_time_stop=True, time_stop_bars=15, time_stop_min_profit_atr=0.3)),
        ("TS 40/1.0", ConfigV2(use_time_stop=True, time_stop_bars=40, time_stop_min_profit_atr=1.0)),

        # Confirmation candles
        ("Confirm 1", ConfigV2(confirm_candles=1)),
        ("Confirm 2", ConfigV2(confirm_candles=2)),

        # SL
        ("SL 2ATR", ConfigV2(use_sl=True, sl_atr_mult=2.0)),
        ("SL 3ATR", ConfigV2(use_sl=True, sl_atr_mult=3.0)),
        ("SL 4ATR", ConfigV2(use_sl=True, sl_atr_mult=4.0)),

        # Volatility sizing
        ("VolSize 1%", ConfigV2(use_vol_sizing=True, vol_sizing_target_risk_pct=1.0, use_sl=True, sl_atr_mult=2.0)),
        ("VolSize 2%", ConfigV2(use_vol_sizing=True, vol_sizing_target_risk_pct=2.0, use_sl=True, sl_atr_mult=2.0)),
        ("VolSize 1.5%", ConfigV2(use_vol_sizing=True, vol_sizing_target_risk_pct=1.5, use_sl=True, sl_atr_mult=2.0)),

        # Position sizing
        ("Pos30%", ConfigV2(position_pct=30.0)),
        ("Pos40%", ConfigV2(position_pct=40.0)),
        ("Pos60%", ConfigV2(position_pct=60.0)),
        ("Pos75%", ConfigV2(position_pct=75.0)),
        ("Pos100%", ConfigV2(position_pct=100.0)),

        # ADX variations
        ("ADX25", ConfigV2(adx_threshold=25)),
        ("ADX35", ConfigV2(adx_threshold=35)),

        # Combos
        ("Sess8-20+TS30", ConfigV2(use_session=True, session_start=8, session_end=20,
                                    use_time_stop=True, time_stop_bars=30, time_stop_min_profit_atr=0.5)),
        ("Sess8-20+SL3", ConfigV2(use_session=True, session_start=8, session_end=20,
                                   use_sl=True, sl_atr_mult=3.0)),
        ("Sess8-20+reentry+TS", ConfigV2(use_session=True, session_start=8, session_end=20,
                                          use_reentry=True, reentry_window=10,
                                          use_time_stop=True, time_stop_bars=30, time_stop_min_profit_atr=0.5)),
        ("TS30+SL3", ConfigV2(use_time_stop=True, time_stop_bars=30, time_stop_min_profit_atr=0.5,
                               use_sl=True, sl_atr_mult=3.0)),
        ("Conf1+TS30", ConfigV2(confirm_candles=1, use_time_stop=True, time_stop_bars=30, time_stop_min_profit_atr=0.5)),
        ("Pos75+TS30", ConfigV2(position_pct=75.0, use_time_stop=True, time_stop_bars=30, time_stop_min_profit_atr=0.5)),
        ("Pos100+TS30", ConfigV2(position_pct=100.0, use_time_stop=True, time_stop_bars=30, time_stop_min_profit_atr=0.5)),
    ]

    for name, cfg in tests:
        r = backtest_v2(df_is, cfg)
        s = score(r)
        if r['total_trades'] > 0:
            marker = " ***" if s > best_score else ""
            print(f"  {name:30s} Tr={r['total_trades']:4d} WR={r['win_rate']:5.1f}% "
                  f"PF={r['profit_factor']:5.2f} Ret={r['return_pct']:8.1f}% "
                  f"DD={r['max_dd_pct']:5.1f}% Score={s:6.1f}{marker}")
            if s > best_score:
                best_score = s
                best_cfg = cfg
                best_r = r
                best_name = name

    # Fine-tune the winner
    print(f"\n{'='*70}")
    print(f"Fine-tuning winner: {best_name}")
    print(f"{'='*70}\n")

    # Try different ST params with the winning config
    for atr_p in [18, 20, 22, 25, 28, 30]:
        for factor in [3.0, 3.5, 4.0, 4.5, 5.0]:
            cfg = ConfigV2(
                st_atr_period=atr_p, st_factor=factor,
                ema_period=best_cfg.ema_period, adx_threshold=best_cfg.adx_threshold,
                use_session=best_cfg.use_session, session_start=best_cfg.session_start,
                session_end=best_cfg.session_end,
                use_time_stop=best_cfg.use_time_stop, time_stop_bars=best_cfg.time_stop_bars,
                time_stop_min_profit_atr=best_cfg.time_stop_min_profit_atr,
                use_reentry=best_cfg.use_reentry, reentry_window=best_cfg.reentry_window,
                confirm_candles=best_cfg.confirm_candles,
                use_sl=best_cfg.use_sl, sl_atr_mult=best_cfg.sl_atr_mult,
                use_vol_sizing=best_cfg.use_vol_sizing,
                vol_sizing_target_risk_pct=best_cfg.vol_sizing_target_risk_pct,
                position_pct=best_cfg.position_pct,
            )
            r = backtest_v2(df_is, cfg)
            s = score(r)
            if s > best_score and r['total_trades'] >= 15:
                best_score = s
                best_cfg = cfg
                best_r = r
                best_name = f"ST({atr_p},{factor})+{best_name}"
                print(f"  NEW BEST ST({atr_p},{factor}): Tr={r['total_trades']} "
                      f"WR={r['win_rate']:.1f}% PF={r['profit_factor']:.2f} "
                      f"Ret={r['return_pct']:.1f}% DD={r['max_dd_pct']:.1f}% Score={s:.1f}")

    # Now try position sizing on the absolute best
    for pos in [30, 40, 50, 60, 75, 100]:
        cfg_copy = ConfigV2(
            st_atr_period=best_cfg.st_atr_period, st_factor=best_cfg.st_factor,
            ema_period=best_cfg.ema_period, adx_threshold=best_cfg.adx_threshold,
            use_session=best_cfg.use_session, session_start=best_cfg.session_start,
            session_end=best_cfg.session_end,
            use_time_stop=best_cfg.use_time_stop, time_stop_bars=best_cfg.time_stop_bars,
            time_stop_min_profit_atr=best_cfg.time_stop_min_profit_atr,
            use_reentry=best_cfg.use_reentry, reentry_window=best_cfg.reentry_window,
            confirm_candles=best_cfg.confirm_candles,
            use_sl=best_cfg.use_sl, sl_atr_mult=best_cfg.sl_atr_mult,
            use_vol_sizing=best_cfg.use_vol_sizing,
            vol_sizing_target_risk_pct=best_cfg.vol_sizing_target_risk_pct,
            position_pct=pos,
        )
        r = backtest_v2(df_is, cfg_copy)
        s = score(r)
        if s > best_score and r['total_trades'] >= 15:
            best_score = s
            best_cfg = cfg_copy
            best_r = r
            best_name = f"Pos{pos}+{best_name}"
            print(f"  NEW BEST Pos{pos}%: Tr={r['total_trades']} "
                  f"WR={r['win_rate']:.1f}% PF={r['profit_factor']:.2f} "
                  f"Ret={r['return_pct']:.1f}% DD={r['max_dd_pct']:.1f}% Score={s:.1f}")

    # =========================================================================
    # FINAL RESULTS
    # =========================================================================
    print(f"\n{'='*70}")
    print(f"FINAL BEST: {best_name}")
    print(f"{'='*70}")
    show(best_r, "IN-SAMPLE")
    show_trade_analysis(best_r)

    print(f"\nConfig:")
    for k, v in best_cfg.__dict__.items():
        if v != ConfigV2().__dict__.get(k) or k in ['st_atr_period', 'st_factor', 'position_pct',
                                                      'adx_threshold', 'ema_period']:
            print(f"  {k}: {v}")

    # OOS validation
    print(f"\n{'='*70}")
    print("OUT-OF-SAMPLE VALIDATION")
    print(f"{'='*70}")
    r_oos = backtest_v2(df_oos, best_cfg)
    show(r_oos, "OOS (2025-2026)")
    if r_oos['total_trades'] > 0:
        show_trade_analysis(r_oos)

    # Full period
    r_full = backtest_v2(df, best_cfg)
    show(r_full, "FULL (2021-2026)")

    # Robustness
    print(f"\n{'='*70}")
    print("ROBUSTNESS CHECK (nearby params on OOS)")
    print(f"{'='*70}")
    perturbations = [
        ("ST period +3", 'st_atr_period', best_cfg.st_atr_period + 3),
        ("ST period -3", 'st_atr_period', max(best_cfg.st_atr_period - 3, 5)),
        ("ST factor +0.5", 'st_factor', best_cfg.st_factor + 0.5),
        ("ST factor -0.5", 'st_factor', max(best_cfg.st_factor - 0.5, 1.0)),
        ("ADX +5", 'adx_threshold', best_cfg.adx_threshold + 5),
        ("ADX -5", 'adx_threshold', max(best_cfg.adx_threshold - 5, 10)),
        ("EMA 150", 'ema_period', 150),
        ("EMA 250", 'ema_period', 250),
    ]

    for name, key, val in perturbations:
        cfg_p = ConfigV2(**{**best_cfg.__dict__, key: val})
        r = backtest_v2(df_oos, cfg_p)
        if r['total_trades'] > 0:
            print(f"  {name:20s} Tr={r['total_trades']:4d} WR={r['win_rate']:5.1f}% "
                  f"PF={r['profit_factor']:5.2f} Ret={r['return_pct']:8.1f}% "
                  f"DD={r['max_dd_pct']:5.1f}%")

    # Cross-validation: test on different year splits
    print(f"\n{'='*70}")
    print("WALK-FORWARD VALIDATION (year by year)")
    print(f"{'='*70}")
    for year in range(2021, 2027):
        df_yr = df[(df['open_time'].dt.year == year)].reset_index(drop=True)
        if len(df_yr) > 500:
            r_yr = backtest_v2(df_yr, best_cfg)
            if r_yr['total_trades'] > 0:
                print(f"  {year}: Tr={r_yr['total_trades']:4d} WR={r_yr['win_rate']:5.1f}% "
                      f"PF={r_yr['profit_factor']:5.2f} Ret={r_yr['return_pct']:8.1f}% "
                      f"DD={r_yr['max_dd_pct']:5.1f}%")


if __name__ == "__main__":
    main()
