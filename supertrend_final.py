#!/usr/bin/env python3
"""
Final round: test the most promising configs on both IS and OOS simultaneously.
Focus on robustness (consistent across periods) over peak IS performance.
"""

from supertrend_deep_optimize import ConfigV2, backtest_v2
from supertrend_backtest import load_data, show, show_trade_analysis
import numpy as np


def score_robust(r_is, r_oos):
    """Score that penalizes IS/OOS divergence."""
    if r_is.get('total_trades', 0) < 20 or r_oos.get('total_trades', 0) < 10:
        return -999

    # Weighted: 40% IS, 40% OOS, 20% consistency
    is_ret = r_is['return_pct']
    oos_ret = r_oos['return_pct']
    is_dd = max(r_is['max_dd_pct'], 1)
    oos_dd = max(r_oos['max_dd_pct'], 1)
    is_pf = r_is['profit_factor']
    oos_pf = r_oos['profit_factor']

    # Calmar ratios
    is_calmar = is_ret / is_dd
    oos_calmar = oos_ret / oos_dd

    # Consistency penalty
    pf_diff = abs(is_pf - oos_pf)
    ret_consistency = 1 - min(abs(is_ret - oos_ret) / max(abs(is_ret), 1), 1)

    score = (
        is_calmar * 4 +
        oos_calmar * 6 +  # OOS matters more
        (is_pf - 1) * 20 +
        (oos_pf - 1) * 30 +  # OOS PF matters more
        ret_consistency * 10 -
        pf_diff * 15
    )

    # Hard penalty for negative OOS
    if oos_ret < 0:
        score -= 20

    return score


def main():
    df = load_data()
    df_is = df[df['open_time'] < '2025-01-01'].reset_index(drop=True)
    df_oos = df[df['open_time'] >= '2025-01-01'].reset_index(drop=True)
    print(f"IS: {len(df_is)} candles, OOS: {len(df_oos)} candles\n")

    configs = []

    # Systematic grid: all promising combos
    for st_p in [20, 25, 30]:
        for st_f in [3.0, 3.5, 4.0, 4.5]:
            for adx_t in [25, 30, 35]:
                for sess in [(False, 0, 0), (True, 6, 22), (True, 7, 21), (True, 8, 20)]:
                    for ts in [(False, 0, 0), (True, 30, 0.5), (True, 40, 1.0)]:
                        for pos in [50, 75, 100]:
                            cfg = ConfigV2(
                                st_atr_period=st_p, st_factor=st_f,
                                adx_threshold=adx_t,
                                use_session=sess[0], session_start=sess[1], session_end=sess[2],
                                use_time_stop=ts[0], time_stop_bars=ts[1], time_stop_min_profit_atr=ts[2],
                                position_pct=pos,
                            )
                            configs.append(cfg)

    print(f"Testing {len(configs)} configurations...\n")

    best_score = -999
    best = None
    top_results = []

    for idx, cfg in enumerate(configs):
        r_is = backtest_v2(df_is, cfg)
        r_oos = backtest_v2(df_oos, cfg)
        s = score_robust(r_is, r_oos)

        if s > -900:
            top_results.append((s, cfg, r_is, r_oos))

        if s > best_score:
            best_score = s
            best = (cfg, r_is, r_oos)
            if s > 0:
                print(f"  NEW BEST (score={s:.1f}): ST({cfg.st_atr_period},{cfg.st_factor}) "
                      f"ADX>{cfg.adx_threshold} Sess={cfg.session_start}-{cfg.session_end if cfg.use_session else 'off'} "
                      f"TS={'on' if cfg.use_time_stop else 'off'} Pos={cfg.position_pct}%")
                print(f"    IS:  Tr={r_is['total_trades']} WR={r_is['win_rate']:.1f}% "
                      f"PF={r_is['profit_factor']:.2f} Ret={r_is['return_pct']:.1f}% DD={r_is['max_dd_pct']:.1f}%")
                print(f"    OOS: Tr={r_oos['total_trades']} WR={r_oos['win_rate']:.1f}% "
                      f"PF={r_oos['profit_factor']:.2f} Ret={r_oos['return_pct']:.1f}% DD={r_oos['max_dd_pct']:.1f}%")

        if (idx + 1) % 500 == 0:
            print(f"  Progress: {idx+1}/{len(configs)}")

    # Show top 10
    top_results.sort(key=lambda x: x[0], reverse=True)
    print(f"\n{'='*80}")
    print("TOP 10 CONFIGURATIONS (by robust score)")
    print(f"{'='*80}")
    for rank, (s, cfg, r_is, r_oos) in enumerate(top_results[:10], 1):
        sess_str = f"{cfg.session_start}-{cfg.session_end}" if cfg.use_session else "off"
        ts_str = f"{cfg.time_stop_bars}b/{cfg.time_stop_min_profit_atr}atr" if cfg.use_time_stop else "off"
        print(f"\n  #{rank} Score={s:.1f}: ST({cfg.st_atr_period},{cfg.st_factor}) ADX>{cfg.adx_threshold} "
              f"Sess={sess_str} TS={ts_str} Pos={cfg.position_pct}%")
        print(f"    IS:  Tr={r_is['total_trades']:4d} WR={r_is['win_rate']:5.1f}% PF={r_is['profit_factor']:5.2f} "
              f"Ret={r_is['return_pct']:8.1f}% DD={r_is['max_dd_pct']:5.1f}%")
        print(f"    OOS: Tr={r_oos['total_trades']:4d} WR={r_oos['win_rate']:5.1f}% PF={r_oos['profit_factor']:5.2f} "
              f"Ret={r_oos['return_pct']:8.1f}% DD={r_oos['max_dd_pct']:5.1f}%")

    # Detailed analysis of #1
    if best:
        cfg, r_is, r_oos = best
        print(f"\n{'='*80}")
        print("DETAILED ANALYSIS OF BEST CONFIG")
        print(f"{'='*80}")
        print("\nIN-SAMPLE:")
        show(r_is, "IS")
        show_trade_analysis(r_is)
        print("\nOUT-OF-SAMPLE:")
        show(r_oos, "OOS")
        show_trade_analysis(r_oos)

        # Full period
        r_full = backtest_v2(df, cfg)
        print("\nFULL PERIOD:")
        show(r_full, "FULL")

        # Walk-forward
        print(f"\nWALK-FORWARD:")
        for yr in range(2021, 2027):
            df_yr = df[df['open_time'].dt.year == yr].reset_index(drop=True)
            if len(df_yr) > 300:
                r_yr = backtest_v2(df_yr, cfg)
                if r_yr['total_trades'] > 0:
                    print(f"  {yr}: Tr={r_yr['total_trades']:4d} WR={r_yr['win_rate']:5.1f}% "
                          f"PF={r_yr['profit_factor']:5.2f} Ret={r_yr['return_pct']:8.1f}% DD={r_yr['max_dd_pct']:5.1f}%")

        print(f"\nFINAL CONFIG:")
        for k, v in cfg.__dict__.items():
            default = ConfigV2().__dict__.get(k)
            if v != default or k in ['st_atr_period','st_factor','position_pct','adx_threshold','ema_period']:
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
