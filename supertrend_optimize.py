#!/usr/bin/env python3
"""
Systematic optimization of Supertrend strategy.
Tests filters individually and in combination, then validates with IS/OOS.
"""

from supertrend_backtest import load_data, backtest, Config, show, show_trade_analysis, analyze
import numpy as np
import itertools


def score(r):
    """Risk-adjusted score. Maximize return per unit of drawdown."""
    if r.get('total_trades', 0) < 20:
        return -999
    ret = r['return_pct']
    dd = max(r['max_dd_pct'], 1)
    pf = r['profit_factor']
    wr = r['win_rate']
    # Penalize low trade count (less reliable)
    trade_bonus = min(r['total_trades'] / 100, 1) * 5
    return ret / dd * 10 + (pf - 1) * 50 + trade_bonus


def main():
    print("Loading data...")
    df = load_data()
    n = len(df)
    print(f"Loaded {n} candles\n")

    # Split data: IS = 2021-2024 (~4yr), OOS = 2025-2026 (~1.5yr)
    split_date = '2025-01-01'
    df_is = df[df['open_time'] < split_date].reset_index(drop=True)
    df_oos = df[df['open_time'] >= split_date].reset_index(drop=True)
    print(f"IS: {len(df_is)} candles ({df_is['open_time'].iloc[0]} to {df_is['open_time'].iloc[-1]})")
    print(f"OOS: {len(df_oos)} candles ({df_oos['open_time'].iloc[0]} to {df_oos['open_time'].iloc[-1]})\n")

    # =========================================================================
    # STEP 1: Test individual filters on IS data
    # =========================================================================
    print("=" * 70)
    print("STEP 1: Individual filter tests (IS data, base ST(20,3))")
    print("=" * 70)

    base = {"st_atr_period": 20, "st_factor": 3.0}

    # Baseline on IS
    r_base = backtest(df_is, Config(**base))
    show(r_base, "Baseline IS")
    print()

    individual_tests = {
        # EMA trend filter
        "EMA100": {**base, "use_ema_filter": True, "ema_period": 100},
        "EMA200": {**base, "use_ema_filter": True, "ema_period": 200},

        # ADX filter (sideways)
        "ADX>15": {**base, "use_adx_filter": True, "adx_threshold": 15},
        "ADX>20": {**base, "use_adx_filter": True, "adx_threshold": 20},
        "ADX>25": {**base, "use_adx_filter": True, "adx_threshold": 25},
        "ADX>30": {**base, "use_adx_filter": True, "adx_threshold": 30},

        # BBW filter (sideways)
        "BBW>1.5": {**base, "use_bbw_filter": True, "bbw_threshold": 1.5},
        "BBW>2.0": {**base, "use_bbw_filter": True, "bbw_threshold": 2.0},
        "BBW>2.5": {**base, "use_bbw_filter": True, "bbw_threshold": 2.5},
        "BBW>3.0": {**base, "use_bbw_filter": True, "bbw_threshold": 3.0},

        # Volume filter
        "Vol>1.0x": {**base, "use_vol_filter": True, "vol_mult": 1.0},
        "Vol>1.2x": {**base, "use_vol_filter": True, "vol_mult": 1.2},
        "Vol>1.5x": {**base, "use_vol_filter": True, "vol_mult": 1.5},

        # RSI filter
        "RSI(70/30)": {**base, "use_rsi_filter": True, "rsi_ob": 70, "rsi_os": 30},
        "RSI(65/35)": {**base, "use_rsi_filter": True, "rsi_ob": 65, "rsi_os": 35},
        "RSI(75/25)": {**base, "use_rsi_filter": True, "rsi_ob": 75, "rsi_os": 25},

        # Session filter
        "Sess 7-21": {**base, "use_session": True, "session_start": 7, "session_end": 21},
        "Sess 8-20": {**base, "use_session": True, "session_start": 8, "session_end": 20},
        "Sess 12-21": {**base, "use_session": True, "session_start": 12, "session_end": 21},

        # SL/TP
        "SL 1.5ATR": {**base, "use_sl": True, "sl_atr_mult": 1.5},
        "SL 2ATR": {**base, "use_sl": True, "sl_atr_mult": 2.0},
        "SL 3ATR": {**base, "use_sl": True, "sl_atr_mult": 3.0},
        "SL+TP 1.5/3": {**base, "use_sl": True, "sl_atr_mult": 1.5, "use_tp": True, "tp_atr_mult": 3.0},
        "SL+TP 2/4": {**base, "use_sl": True, "sl_atr_mult": 2.0, "use_tp": True, "tp_atr_mult": 4.0},
        "SL+TP 2/6": {**base, "use_sl": True, "sl_atr_mult": 2.0, "use_tp": True, "tp_atr_mult": 6.0},

        # Partial TP
        "PTP 2/6/50": {**base, "use_sl": True, "sl_atr_mult": 2.0,
                        "use_partial_tp": True, "tp1_atr_mult": 2.0, "use_tp": True, "tp_atr_mult": 6.0, "tp1_pct": 50},

        # Position sizing
        "Pos50%": {**base, "position_pct": 50.0},
        "Pos75%": {**base, "position_pct": 75.0},

        # Different ST params
        "ST(14,3)": {"st_atr_period": 14, "st_factor": 3.0},
        "ST(14,2.5)": {"st_atr_period": 14, "st_factor": 2.5},
        "ST(20,2.5)": {"st_atr_period": 20, "st_factor": 2.5},
        "ST(30,3)": {"st_atr_period": 30, "st_factor": 3.0},
        "ST(30,2.5)": {"st_atr_period": 30, "st_factor": 2.5},
    }

    results = {}
    for name, params in individual_tests.items():
        r = backtest(df_is, Config(**params))
        results[name] = (r, params)
        s = score(r)
        marker = " ***" if s > score(r_base) else ""
        if r['total_trades'] > 0:
            print(f"  {name:20s} Tr={r['total_trades']:4d} WR={r['win_rate']:5.1f}% "
                  f"PF={r['profit_factor']:5.2f} Ret={r['return_pct']:8.1f}% "
                  f"DD={r['max_dd_pct']:5.1f}% Score={s:6.1f}{marker}")

    # =========================================================================
    # STEP 2: Best filter combinations
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Filter combinations (IS data)")
    print("=" * 70)

    combos = [
        ("ADX25+EMA200", {**base, "use_adx_filter": True, "adx_threshold": 25,
                          "use_ema_filter": True, "ema_period": 200}),
        ("ADX20+EMA200", {**base, "use_adx_filter": True, "adx_threshold": 20,
                          "use_ema_filter": True, "ema_period": 200}),
        ("ADX25+BBW2", {**base, "use_adx_filter": True, "adx_threshold": 25,
                        "use_bbw_filter": True, "bbw_threshold": 2.0}),
        ("ADX20+RSI70", {**base, "use_adx_filter": True, "adx_threshold": 20,
                         "use_rsi_filter": True, "rsi_ob": 70, "rsi_os": 30}),
        ("EMA200+BBW2", {**base, "use_ema_filter": True, "ema_period": 200,
                         "use_bbw_filter": True, "bbw_threshold": 2.0}),
        ("ADX25+EMA200+SL2", {**base, "use_adx_filter": True, "adx_threshold": 25,
                               "use_ema_filter": True, "ema_period": 200,
                               "use_sl": True, "sl_atr_mult": 2.0}),
        ("ADX20+EMA200+SL2+TP6", {**base, "use_adx_filter": True, "adx_threshold": 20,
                                    "use_ema_filter": True, "ema_period": 200,
                                    "use_sl": True, "sl_atr_mult": 2.0,
                                    "use_tp": True, "tp_atr_mult": 6.0}),
        ("ADX25+EMA200+PTP", {**base, "use_adx_filter": True, "adx_threshold": 25,
                               "use_ema_filter": True, "ema_period": 200,
                               "use_sl": True, "sl_atr_mult": 2.0,
                               "use_partial_tp": True, "tp1_atr_mult": 2.0,
                               "use_tp": True, "tp_atr_mult": 6.0, "tp1_pct": 50}),
        ("BBW2.5+EMA200", {**base, "use_bbw_filter": True, "bbw_threshold": 2.5,
                           "use_ema_filter": True, "ema_period": 200}),
        ("BBW3+EMA200", {**base, "use_bbw_filter": True, "bbw_threshold": 3.0,
                         "use_ema_filter": True, "ema_period": 200}),
        ("ADX25+Vol1.2", {**base, "use_adx_filter": True, "adx_threshold": 25,
                          "use_vol_filter": True, "vol_mult": 1.2}),
        ("All filters light", {**base, "use_adx_filter": True, "adx_threshold": 20,
                                "use_ema_filter": True, "ema_period": 200,
                                "use_rsi_filter": True, "rsi_ob": 75, "rsi_os": 25}),
        ("All filters medium", {**base, "use_adx_filter": True, "adx_threshold": 25,
                                 "use_ema_filter": True, "ema_period": 200,
                                 "use_rsi_filter": True, "rsi_ob": 70, "rsi_os": 30,
                                 "use_sl": True, "sl_atr_mult": 2.0}),
        # ST param combos
        ("ST30_3+ADX25+EMA200", {"st_atr_period": 30, "st_factor": 3.0,
                                  "use_adx_filter": True, "adx_threshold": 25,
                                  "use_ema_filter": True, "ema_period": 200}),
        ("ST14_3+ADX25+EMA200", {"st_atr_period": 14, "st_factor": 3.0,
                                  "use_adx_filter": True, "adx_threshold": 25,
                                  "use_ema_filter": True, "ema_period": 200}),
        ("ST20_2.5+ADX25+EMA200", {"st_atr_period": 20, "st_factor": 2.5,
                                    "use_adx_filter": True, "adx_threshold": 25,
                                    "use_ema_filter": True, "ema_period": 200}),
    ]

    best_combo_score = -999
    best_combo = None

    for name, params in combos:
        r = backtest(df_is, Config(**params))
        s = score(r)
        if r['total_trades'] > 0:
            print(f"  {name:30s} Tr={r['total_trades']:4d} WR={r['win_rate']:5.1f}% "
                  f"PF={r['profit_factor']:5.2f} Ret={r['return_pct']:8.1f}% "
                  f"DD={r['max_dd_pct']:5.1f}% Score={s:6.1f}")
            if s > best_combo_score:
                best_combo_score = s
                best_combo = (name, params, r)

    # =========================================================================
    # STEP 3: Fine-tune the best combo
    # =========================================================================
    if best_combo:
        print(f"\n{'='*70}")
        print(f"STEP 3: Fine-tuning best combo: {best_combo[0]}")
        print(f"{'='*70}")

        bp = best_combo[1].copy()
        best_fine_score = best_combo_score
        best_fine = best_combo

        # Fine-tune ST params
        for atr_p in [12, 14, 16, 18, 20, 25, 30]:
            for factor in [2.0, 2.5, 3.0, 3.5, 4.0]:
                p = bp.copy()
                p['st_atr_period'] = atr_p
                p['st_factor'] = factor
                r = backtest(df_is, Config(**p))
                s = score(r)
                if s > best_fine_score and r['total_trades'] >= 20:
                    best_fine_score = s
                    best_fine = (f"ST({atr_p},{factor})+filters", p, r)
                    print(f"  NEW BEST: ST({atr_p},{factor}) Tr={r['total_trades']} "
                          f"WR={r['win_rate']:.1f}% PF={r['profit_factor']:.2f} "
                          f"Ret={r['return_pct']:.1f}% DD={r['max_dd_pct']:.1f}% Score={s:.1f}")

        # Fine-tune ADX threshold
        if 'use_adx_filter' in bp and bp.get('use_adx_filter'):
            for adx_t in [15, 18, 20, 22, 25, 28, 30, 35]:
                p = best_fine[1].copy()
                p['adx_threshold'] = adx_t
                r = backtest(df_is, Config(**p))
                s = score(r)
                if s > best_fine_score and r['total_trades'] >= 20:
                    best_fine_score = s
                    best_fine = (f"ADX>{adx_t}+best", p, r)
                    print(f"  NEW BEST ADX>{adx_t}: Tr={r['total_trades']} "
                          f"WR={r['win_rate']:.1f}% PF={r['profit_factor']:.2f} "
                          f"Ret={r['return_pct']:.1f}% DD={r['max_dd_pct']:.1f}% Score={s:.1f}")

        # Add SL/TP variations
        for sl in [0, 1.5, 2.0, 2.5, 3.0]:
            for tp in [0, 3.0, 4.0, 5.0, 6.0, 8.0]:
                if tp > 0 and sl == 0:
                    continue
                if tp > 0 and tp <= sl:
                    continue
                p = best_fine[1].copy()
                p['use_sl'] = sl > 0
                p['sl_atr_mult'] = sl
                p['use_tp'] = tp > 0
                p['tp_atr_mult'] = tp
                p['use_partial_tp'] = False
                r = backtest(df_is, Config(**p))
                s = score(r)
                if s > best_fine_score and r['total_trades'] >= 20:
                    best_fine_score = s
                    best_fine = (f"SL{sl}/TP{tp}+best", p, r)
                    print(f"  NEW BEST SL{sl}/TP{tp}: Tr={r['total_trades']} "
                          f"WR={r['win_rate']:.1f}% PF={r['profit_factor']:.2f} "
                          f"Ret={r['return_pct']:.1f}% DD={r['max_dd_pct']:.1f}% Score={s:.1f}")

        # Try partial TP on the best
        for tp1_m in [1.5, 2.0, 2.5]:
            for tp1_pct in [30, 40, 50, 60]:
                for tp2_m in [4.0, 5.0, 6.0, 8.0]:
                    if tp2_m <= tp1_m:
                        continue
                    p = best_fine[1].copy()
                    p['use_sl'] = True
                    if 'sl_atr_mult' not in p or p.get('sl_atr_mult', 0) == 0:
                        p['sl_atr_mult'] = 2.0
                    p['use_partial_tp'] = True
                    p['tp1_atr_mult'] = tp1_m
                    p['tp1_pct'] = tp1_pct
                    p['use_tp'] = True
                    p['tp_atr_mult'] = tp2_m
                    r = backtest(df_is, Config(**p))
                    s = score(r)
                    if s > best_fine_score and r['total_trades'] >= 20:
                        best_fine_score = s
                        best_fine = (f"PTP{tp1_m}/{tp2_m}/{tp1_pct}%+best", p, r)
                        print(f"  NEW BEST PTP({tp1_m},{tp2_m},{tp1_pct}%): Tr={r['total_trades']} "
                              f"WR={r['win_rate']:.1f}% PF={r['profit_factor']:.2f} "
                              f"Ret={r['return_pct']:.1f}% DD={r['max_dd_pct']:.1f}% Score={s:.1f}")

        # Position sizing
        for pos in [50, 75, 100]:
            p = best_fine[1].copy()
            p['position_pct'] = pos
            r = backtest(df_is, Config(**p))
            s = score(r)
            if s > best_fine_score and r['total_trades'] >= 20:
                best_fine_score = s
                best_fine = (f"Pos{pos}%+best", p, r)
                print(f"  NEW BEST Pos{pos}%: Tr={r['total_trades']} "
                      f"WR={r['win_rate']:.1f}% PF={r['profit_factor']:.2f} "
                      f"Ret={r['return_pct']:.1f}% DD={r['max_dd_pct']:.1f}% Score={s:.1f}")

        print(f"\n{'='*70}")
        print(f"BEST IN-SAMPLE RESULT: {best_fine[0]}")
        print(f"{'='*70}")
        show(best_fine[2], "IS")
        show_trade_analysis(best_fine[2])
        print(f"\nParams: {best_fine[1]}")

        # =====================================================================
        # STEP 4: OUT-OF-SAMPLE VALIDATION
        # =====================================================================
        print(f"\n{'='*70}")
        print("STEP 4: OUT-OF-SAMPLE VALIDATION")
        print(f"{'='*70}")

        r_oos = backtest(df_oos, Config(**best_fine[1]))
        show(r_oos, "OOS (2025-2026)")
        if r_oos['total_trades'] > 0:
            show_trade_analysis(r_oos)

        # Also test on full dataset
        r_full = backtest(df, Config(**best_fine[1]))
        show(r_full, "FULL (2021-2026)")

        # Test baseline on OOS for comparison
        r_base_oos = backtest(df_oos, Config(**base))
        show(r_base_oos, "Baseline OOS")

        # =====================================================================
        # STEP 5: Robustness check - nearby parameters
        # =====================================================================
        print(f"\n{'='*70}")
        print("STEP 5: Robustness check - nearby params on OOS")
        print(f"{'='*70}")

        bp_final = best_fine[1].copy()
        # Perturb each param slightly
        perturbations = [
            ("ST_period +2", "st_atr_period", bp_final.get('st_atr_period', 20) + 2),
            ("ST_period -2", "st_atr_period", bp_final.get('st_atr_period', 20) - 2),
            ("ST_factor +0.5", "st_factor", bp_final.get('st_factor', 3.0) + 0.5),
            ("ST_factor -0.5", "st_factor", bp_final.get('st_factor', 3.0) - 0.5),
        ]
        if bp_final.get('use_adx_filter'):
            perturbations.extend([
                ("ADX +5", "adx_threshold", bp_final.get('adx_threshold', 25) + 5),
                ("ADX -5", "adx_threshold", bp_final.get('adx_threshold', 25) - 5),
            ])

        for name, key, val in perturbations:
            p = bp_final.copy()
            p[key] = val
            r = backtest(df_oos, Config(**p))
            if r['total_trades'] > 0:
                print(f"  {name:20s} Tr={r['total_trades']:4d} WR={r['win_rate']:5.1f}% "
                      f"PF={r['profit_factor']:5.2f} Ret={r['return_pct']:8.1f}% "
                      f"DD={r['max_dd_pct']:5.1f}%")


if __name__ == "__main__":
    main()
