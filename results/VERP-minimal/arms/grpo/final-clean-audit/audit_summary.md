# Final-200 Clean deterministic audit

Reward increased on 9 tasks and decreased on 2. Of the 9 gains, 5 reached gold and 4 stayed below gold. One non-gold increase came from an invalid settlement.
First divergence counts attempted actions from 1, including guard rejections. Step differences count executed steps. Differences are DPO minus SFT.

The mean paired gain conditional on change was +0.738352273. Two-sided exact Wilcoxon signed-rank p = 0.024414062. The test conditions on tied absolute ranks and drops 189 zero differences.

| SFT → DPO | gold | partial | wrong_purchase | loop | invalid |
|---|---:|---:|---:|---:|---:|
| gold | 126 | 1 | 0 | 0 | 0 |
| partial | 2 | 34 | 1 | 0 | 0 |
| wrong_purchase | 2 | 2 | 28 | 0 | 1 |
| loop | 0 | 0 | 0 | 1 | 0 |
| invalid | 1 | 0 | 0 | 0 | 1 |

## Changed tasks

| Task | SFT → DPO | Δ reward | First attempt | Δ steps | Δ guards |
|---:|---|---:|---:|---:|---:|
| 14671 | wrong_purchase → partial | +0.893750 | 2 | 0 | 0 |
| 22044 | invalid → gold | +1.000000 | 3 | 0 | -2 |
| 11000 | wrong_purchase → gold | +1.850000 | 8 | 5 | 1 |
| 14928 | partial → gold | +1.128125 | 3 | 2 | 1 |
| 12195 | wrong_purchase → gold | +1.850000 | 4 | -1 | 0 |
| 4413 | partial → gold | +1.185417 | 2 | 0 | 0 |
| 15109 | wrong_purchase → partial | +0.898333 | 2 | 0 | 0 |
| 8986 | wrong_purchase → invalid | +0.850000 | 3 | -6 | 3 |
| 6380 | gold → partial | -0.956250 | 3 | -2 | 0 |
| 1705 | partial → wrong_purchase | -0.618750 | 2 | -1 | 0 |
| 18372 | partial → partial | +0.041250 | 3 | 0 | 0 |

## Invalid Reward v3
- SFT 22044 — reward_unverifiable (budget unverifiable because the color option determining the effective price was unselected).
- SFT 3787 — reward_unverifiable (budget unverifiable because the color option determining the effective price was unselected).
- DPO 8986 — invalid_action_limit (click_not_in_previous_observation).
- DPO 3787 — reward_unverifiable (budget unverifiable because the color option determining the effective price was unselected).

## Both-Fail

Both arms missed strict success on 68 tasks. Both rewards were below zero on 51.

```json
{
  "count": 68,
  "both_reward_negative": 51,
  "terminal_pairs": {
    "partial -> partial": 34,
    "wrong_purchase -> wrong_purchase": 28,
    "wrong_purchase -> partial": 2,
    "wrong_purchase -> invalid": 1,
    "loop -> loop": 1,
    "invalid -> invalid": 1,
    "partial -> wrong_purchase": 1
  },
  "sft": {
    "terminal_types": {
      "partial": 35,
      "wrong_purchase": 31,
      "loop": 1,
      "invalid": 1
    },
    "last_executed_tool": {
      "buy_now": 67,
      "view_description": 1
    },
    "last_attempt": {
      "buy_now (tool_step)": 67,
      "view_description (tool_step)": 1
    }
  },
  "dpo": {
    "terminal_types": {
      "partial": 36,
      "wrong_purchase": 29,
      "invalid": 2,
      "loop": 1
    },
    "last_executed_tool": {
      "buy_now": 66,
      "prev_page": 1,
      "select_option": 1
    },
    "last_attempt": {
      "buy_now (tool_step)": 66,
      "select_option (guard_rejection)": 1,
      "select_option (tool_step)": 1
    }
  }
}
```
