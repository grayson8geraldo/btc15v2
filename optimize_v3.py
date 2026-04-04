#!/usr/bin/env python3
"""Fine-tune around the best v3 config: max_sl_atr=2, disp=1.0, swing=5"""

from backtest_v3 import load_data, run, show, Config
import itertools

df = load_data()
print(f"Loaded {len(df)} candles\n")

grid = {
    'max_sl_atr': [1.5, 2.0, 2.5, 3.0],
    'disp_atr_mult': [0.8, 1.0, 1.2],
    'swing_len': [4, 5, 6, 7, 8],
    'tp1_rr': [1.5, 2.0, 2.5, 3.0],
    'tp2_rr': [3.0, 4.0, 5.0, 6.0],
    'sl_buffer_atr': [0.2, 0.3, 0.5],
    'tp1_pct': [40, 50, 60],
    'trail_atr': [1.0, 1.5, 2.0],
    'fvg_min_pct': [0.05, 0.1],
}

keys = list(grid.keys())
values = list(grid.values())
total = 1
for v in values:
    total *= len(v)
print(f"Testing {total} combinations\n")

best_score = -999
best = None
tested = 0

for combo in itertools.product(*values):
    params = dict(zip(keys, combo))
    # Skip invalid: tp2 must be > tp1
    if params['tp2_rr'] <= params['tp1_rr']:
        tested += 1
        continue

    cfg = Config(**params)
    r = run(df, cfg)

    if r['total_trades'] < 30:
        tested += 1
        continue

    # Score: maximize risk-adjusted return
    ret = r['return_pct']
    dd = max(r['max_dd_pct'], 1)
    pf = r['profit_factor']
    wr = r['win_rate']

    # Calmar ratio + bonuses
    score = ret / dd * 10 + (pf - 1) * 30 + (wr - 40) * 0.5
    if ret < 0:
        score -= 50

    if score > best_score:
        best_score = score
        best = (params, r, cfg)
        print(f"NEW BEST (score={score:.1f})")
        show(r, str(params), cfg)

    tested += 1
    if tested % 500 == 0:
        print(f"Progress: {tested}/{total}")

print("\n" + "="*60)
print("FINAL BEST:")
if best:
    params, r, cfg = best
    print(f"Score: {best_score:.1f}")
    print(f"Params: {params}")
    show(r, "BEST", cfg)

    # Print detailed results
    print(f"\n  Max Consec Wins: {r['max_consec_wins']}")
    print(f"  Max Consec Losses: {r['max_consec_losses']}")

    # Show some sample trades
    print("\n  Sample winning trades:")
    wins = [t for t in r['trades'] if t.pnl > 0][:5]
    for t in wins:
        print(f"    {t.direction} entry={t.entry_price:.0f} exit={t.exit_price:.0f} pnl=${t.pnl:.4f} ({t.exit_reason})")

    print("\n  Sample losing trades:")
    losses = [t for t in r['trades'] if t.pnl <= 0][:5]
    for t in losses:
        print(f"    {t.direction} entry={t.entry_price:.0f} exit={t.exit_price:.0f} pnl=${t.pnl:.4f} ({t.exit_reason})")
