# Robustness check

Built 2026-12-04. The last look at an alpha before I submit it by hand: stress tests, a verdict by limits
that are fixed before the tests run, then the final verdict of an LLM. It is advice for my own decision.
**Nothing is submitted, and no code can submit** (the client still refuses `POST /alphas/<id>/submit`).

Code: `src/vault/agent/robustlab.py`. Table: `robust_checks` (migration 024). Settings: `robustness:` in
`config/agent.yaml`. Dashboard tab: **Robustness check**. Tests: `tests/test_robustlab.py`.

## Where the tests come from

Three BRAIN community posts. They are guidance from other consultants, **not BRAIN rules**:

| Tag | Post | What it gives |
|---|---|---|
| [RT] | "Robustness Test" | rank and sign test, sub- and super-universe, self out-of-sample |
| [ST] | "Before You Submit: Five Stress Tests..." | time, parameters, universe, delay and lag, region |
| [KM] | "Key Metrics and Tips..." | turnover band, correlation, economic sense |

Every limit in the config names its source. **mine** marks a limit no post gives a number for: a starting
value that I should set myself. Two ideas of [ST] shape the whole lab:

- *Decide what counts as a failure before you look.* Limits live in the config and the Settings tab; the lab
  never tunes an alpha until a test passes, and it never changes the alpha at all.
- *One failure is information. A pattern of failures is a verdict.*

## How one check runs

1. **Requested.** By me (alpha ids in the tab, or the *Robustness check* button in the Pipeline / Ready
   rows), or by the agent for its own finalists (`robustness.auto`: the best Sharpe first, at most
   `per_day` a day, only from `min_sharpe`). Hand-made alphas work too: an id the vault does not know is
   read once with `GET /alphas/<id>`. SuperAlphas and alphas with Sharpe at or below 0 are refused.
2. **Testing.** Up to `max_sims` (20) test simulations are queued in lane `check`. This lane is taken
   **before everything else** in the queue, is not held back by the operator limit, and is not cancelled
   by the neutralization choice of the Research tab. A simulation that was already run (same expression
   and settings) is used again, not simulated twice. They count against the daily simulation quota.
3. **Judging.** The scorecard is built, the rules give their verdict, then an LLM reads the scorecard.
4. **Done.** The final verdict is the **more careful** of the two: SUBMIT, HOLD or DROP.

### The tests

| Group | Test | How | Limit (default) | From |
|---|---|---|---|---|
| Platform checks | In-sample checks | the alpha's own checks from BRAIN | no failing check | platform |
| Time | Losing years | daily PnL by year | two in a row = warning | [ST] 1 |
| Time | Best year's share | profit of the best year / all profit | at most 50 % | [ST] 1 |
| Time | Sharpe without the best year | | stays positive | [ST] 1 |
| Time | First half against second half | | second keeps 50 % | mine |
| Self out-of-sample | Sharpe of the last 2 years against before | | keeps 70 % | [RT] |
| Self out-of-sample | Turnover of the last 2 years against before | one read of the turnover series | ratio at most 1.0 | [RT] |
| Weights | Rank test | `rank(alpha)` | keeps 50 % of the Sharpe | [RT] |
| Weights | Sign test | `sign(alpha)` | keeps 40 % | [RT] |
| Delay and lag | 1 extra day of lag | `ts_delay(alpha, 1)` | keeps 50 %; below = a cliff | [ST] 4, mine |
| Delay and lag | 2, 5, 10 extra days | `ts_delay(alpha, k)` | shown as a curve (information) | [ST] 4 |
| Delay and lag | The other delay | same alpha in delay 0 / 1 | warns under 80 % (D1 to D0) or 30 % (D0 to D1) | [ST] 4, mine |
| Parameters | Windows x0.7 and x1.4 | lookbacks changed | each keeps 70 %, never the other sign | [ST] 2, mine |
| Parameters | Decay half / double, neutralization one step coarser / finer, truncation half / double | settings changed | the same | [ST] 2, mine |
| Parameters | Plateau or peak | median of all neighbours | keeps 70 % | [ST] 2, mine |
| Universe | Sub-universes (2) | same alpha in smaller TOP universes | 0.75 x sqrt(sub size / size) x Sharpe | [RT] [ST] 3 |
| Universe | Super-universe | the next wider one | keeps 70 % | [RT] |
| Region | One other region | where every data field exists | same sign = evidence; never a verdict alone | [ST] 5 |
| Correlation | Self-correlation | only what I measured with **Check corr** | under 0.5, ideally under 0.3 | [KM] 4 |
| Key metrics | Turnover | | between 5 % and 25 % (a tip: only a warning) | [KM] 2 |

A test that cannot run is shown as **left out** with the reason (no such universe, the data field does not
exist in the other region, turnover series unreadable, ...). It is never counted as passed.

**Correlation is never checked by the lab.** BRAIN slows down when several correlation checks run, so that
stays a button I press (Pipeline row, *Check corr*). The scorecard reads the stored result, or says
"not measured yet".

### The rule verdict

- fails in `verdict.drop_failed_groups` (2) or more **groups** = **DROP** (a pattern)
- a fail in one group = **HOLD** (information: understand it first)
- fewer than `verdict.min_tests` (6) judged tests = **HOLD** (not enough evidence)
- otherwise **SUBMIT**

Warnings do not change the verdict; they are in the scorecard and the LLM reads them.

### The LLM verdict

The LLM (the provider chain of the Settings tab, role *coach*) gets the scorecard, the rule verdict and the
alpha's numbers, and answers with a verdict, the economic thesis ("why should this earn money"), a reason and
concerns. Rules that the code enforces:

- It may be **more careful** than the rules, **never less**: a DROP by the rules stays a DROP.
- SUBMIT from an LLM that saw the formula but gave no thesis becomes HOLD ([KM]: economic sense first).
- My own formulas (style lane, ports of my submitted alphas, idea files, hand-made alphas) are shown only
  to providers marked *sees my alphas*. Other providers judge on the numbers alone; the tab says so.
- No provider for `llm.wait_minutes` (30): the rule verdict stands. **Ask the LLM again** on the tab asks
  once more later without repeating a simulation.
- At most `llm.max_calls_per_day` (60) calls a day; each is logged in `llm_calls` (purpose `robust:verdict`).

## The tab

- Four counters: being checked, and verdicts submit / hold / drop.
- *Check an alpha before you submit it*: paste ids; switch the automatic check of finalists, its Sharpe
  floor and daily number; switch the LLM verdict.
- One line per check: verdict, alpha, state, how many tests passed / warned / failed / were left out. Open
  it for the final verdict, what the LLM said, and the scorecard with the limit and source of every test.
- Buttons: **Ask the LLM again**, **Check again** (a new check; simulations already run are reused),
  **Cancel this check** (drops its waiting test simulations).
- The Alphas tab (every view, "Ready to submit" included) shows the verdict as a chip in the State column.

## What the platform sees

Reads (`GET`) and `POST /simulations` for the test simulations, inside the daily quota: nothing else. No
correlation call, no `/check`, no tags, no submit. A test in `tests/test_robustlab.py` asserts exactly this.

## Not verified yet

- Built and tested against the fake simulator of the tests only: not yet run against the live platform or
  a real LLM provider.
- The limits marked **mine** are starting values. Set them (Settings tab, "Robustness check") before
  relying on a verdict; do not change them after seeing a result.
- After an update, restart the dashboard and the agent once: migration 024 adds the table.
