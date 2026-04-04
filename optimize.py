#!/usr/bin/env python3
"""
Parameter optimizer for SMC BTC 15m Strategy.
Tests parameter combinations to find optimal settings.
"""

import itertools
from backtest import load_data, run_backtest, Config, print_results
import numpy as np


def score_results(results: dict, cfg: Config) -> float:
    """Score a backtest result. Higher is better."""
    if "error" in results or results['total_trades'] < 50:
        return -999

    # We want: high return, low drawdown, decent win rate, good profit factor
    ret = results['total_return_pct']
    dd = results['max_drawdown_pct']
    wr = results['win_rate']
    pf = results['profit_factor']
    trades = results['total_trades']

    # Penalize too few or too many trades
    trade_penalty = 0
    if trades < 100:
        trade_penalty = -50
    elif trades > 5000:
        trade_penalty = -30

    # Calmar-like ratio (return / max_dd)
    calmar = ret / max(dd, 1) if dd > 0 else ret

    # Combined score
    score = (
        calmar * 2 +
        ret * 0.1 +
        (pf - 1) * 50 +  # Bonus for profit factor > 1
        (wr - 50) * 2 +  # Bonus for win rate > 50%
        trade_penalty
    )

    return score


def optimize():
    print("Loading data...")
    df = load_data('/home/user/btc15v2')
    print(f"Loaded {len(df)} candles\n")

    # Parameter grid
    param_grid = {
        'min_confluence': [3, 4, 5],
        'sl_atr_mult': [1.0, 1.5, 2.0, 2.5],
        'tp1_ratio': [1.5, 2.0, 2.5],
        'tp2_ratio': [3.0, 4.0, 5.0],
        'ms_length': [15, 20, 30],
        'tp1_close_pct': [40, 50, 60],
        'risk_pct': [2.0, 3.0],
    }

    # Total combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    total = 1
    for v in values:
        total *= len(v)
    print(f"Testing {total} combinations...\n")

    best_score = -999
    best_cfg = None
    best_results = None
    tested = 0

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        cfg = Config(**params)

        try:
            results = run_backtest(df.copy(), cfg)
            score = score_results(results, cfg)

            if score > best_score:
                best_score = score
                best_cfg = cfg
                best_results = results
                print(f"  New best (score={score:.1f}): confluence={params['min_confluence']}, "
                      f"sl_atr={params['sl_atr_mult']}, tp1={params['tp1_ratio']}, "
                      f"tp2={params['tp2_ratio']}, ms_len={params['ms_length']}, "
                      f"tp1_close={params['tp1_close_pct']}%, risk={params['risk_pct']}%")
                print(f"    Return={results['total_return_pct']:.1f}%, WR={results['win_rate']:.1f}%, "
                      f"PF={results['profit_factor']:.2f}, DD={results['max_drawdown_pct']:.1f}%, "
                      f"Trades={results['total_trades']}")
        except Exception as e:
            pass

        tested += 1
        if tested % 100 == 0:
            print(f"  Progress: {tested}/{total}")

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)

    if best_results:
        print(f"\nBest Parameters:")
        for key in keys:
            print(f"  {key}: {getattr(best_cfg, key)}")
        print(f"\nBest Score: {best_score:.1f}")
        print_results(best_results, best_cfg)

    return best_cfg, best_results


if __name__ == "__main__":
    optimize()
