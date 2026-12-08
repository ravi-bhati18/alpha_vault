# Osmosis lab

Built 2026-12-08. Which of my submitted alphas get Osmosis points, and how many. The lab reads, measures and
suggests. **It changes nothing on the platform by itself**: points are written only when I open "Apply this
suggestion to BRAIN" on a suggestion, type the confirmation and press the button.

Code: `src/vault/agent/osmosis.py`. Table: `osmosis_runs`, column `alphas.osmosis_points` (migration 025).
Settings: `osmosis:` in `config/agent.yaml`. Dashboard tab: **Osmosis**. Tests: `tests/test_osmosis.py`.

## What Osmosis is, and its rules

From the platform's own Learn page, "Osmosis Allocation Guide for Consultants" (tag **[OG]**; read from the
vault's synced copy of the page, last changed on the platform 2026-09-18), and the announcements in
`platform_messages`. The lab's defaults are these rules; nothing here is invented.

- Osmosis is my personal combo of alphas, built from the points I give to alphas inside a **scope**
  (region x delay). The platform computes the PnL of that combo every day and uses it as a multiplier of the
  daily base payment, as "Combined Osmosis Performance" in Genius, and as "Daily Osmosis Rank".
- Points in **at least 3 scopes**. In a scope: **exactly 100,000 points on at least 10 alphas**. No minimum
  per alpha. Every alpha type counts (regular, Atom, Power Pool, SuperAlpha); an RA parent cannot carry
  points, its children can. Alphas submitted at any date count.
- **Points lock weekly.** The points as of Sunday 23:59 EST are used 8 days later for one week (the guide's
  example: locked Sunday 8 Feb, used Monday 16 Feb to Sunday 22 Feb). Changing them in between costs nothing.
- A scope without a valid allocation gives no rank.

The guide's tips, which the lab turns into steps:

| Tip of the guide | What the lab does |
|---|---|
| Leave out alphas whose Sharpe falls by about 60% or more under investability constraints, unless the alpha is unique in the selection or built on a different dataset | `score.investable_keep_min` 0.4, with exactly those two exceptions |
| Turnover buckets under 10%, 10 to 20%, over 20%; over 20% only with a robust investable Sharpe | score x `turnover_penalty` when over 20% and the investable Sharpe keeps under `turnover_keep`; the buckets are shown |
| Evaluate intra-set correlations, eliminate highly correlated alphas | daily PnL of the best alphas is compared; at or above `select.corr_max` two alphas are one idea and the better one carries the points |
| Remove alphas that draw down together | the same correlations lower the weight of alphas that move with others; the mix shows its weakest year and deepest drawdown |
| Diversify across datasets and categories | `weights.max_category_share`, `weights.max_dataset_share`; the spread is shown |
| Diversify across operators and neutralizations | shown per mix and given to the LLM (no hard limit) |
| Aim for a larger number of high-quality alphas | up to `select.max_alphas` (40), every alpha above `select.keep_score` of the best |
| Control volatility; concentrated combos swing | `weights.max_alpha_share`, calmer alphas get somewhat more (`weights.vol_power`) |
| Avoid frequent radical reshuffles, adjust gradually | `gradual.max_move`: with a valid allocation in place, a suggestion moves at most half of the points |
| Re-run old alphas with MaxTrade ON | not done by the lab (it simulates nothing); max trade is shown to the LLM |

**mine** marks every number the guide does not give (0.7 for "one idea", 15% per alpha, 35% per category,
...). They are starting values in `config/agent.yaml` and the Settings tab, "Osmosis lab". Set them myself.

## How a suggestion is made

1. **Read.** `GET /users/self/alphas?status=ACTIVE` for the scope (the scope filter is tried first; if the
   platform refuses it, the whole submitted list is read). Each item carries `osmosisPoints`. One page per
   loop of the agent.
2. **Score.** From numbers the platform reports for the alpha:
   `score = investable Sharpe x how it held up x turnover penalty`.
   - investable Sharpe = `is.investabilityConstrained.sharpe`. Where the platform does not report it, the
     plain Sharpe x the scope's median "kept" share is used, and the alpha is marked as estimated.
   - held up = the out-of-sample to in-sample Sharpe ratio (`os.osISSharpeRatio`) and the Sharpe of the last
     2 years of the backtest against all of it, each moving the score by at most x0.5 to x1.2.
3. **Compare.** The daily PnL of the best `shortlist` (150) alphas by score, and of every alpha that has
   points now, is read once (`GET /alphas/<id>/recordsets/pnl`, kept in `alpha_pnl`) and correlated over the
   last 4 years. An alpha whose PnL was not read is never given points on the claim that it is unique:
   unknown is not unique.
4. **Rules.** Best score first; an alpha that is the same idea as one already in the mix is left out; the
   guide's investability rule with its two exceptions; alphas far below the best are left out; at least 10
   are kept. Points in proportion to `score x 1 / (1 + sum of its positive correlations with the mix) x calm`,
   then the limits per alpha, data category and dataset, then whole points that add up to exactly 100,000.
5. **LLM.** The provider chain of the Settings tab (role `review`) gets the table (labels A01, A02, ...; never
   alpha ids), the allocation by the rules and the guide in short, and answers with the final split, a reason
   per alpha, a summary and risks. The code then enforces the platform's rules on its answer: only alphas of
   the table, at least 10, the limit per alpha, exactly 100,000. An answer that cannot keep them is not used.
   Formulas go only to providers marked *sees my alphas*.
6. **Gradual.** When the scope already holds a valid allocation, the suggestion moves at most
   `gradual.max_move` of the points toward the target; the tab shows both.

No provider, or the LLM switched off: the allocation by the rules is the suggestion. **Ask the LLM again**
asks once more without reading anything again.

The **estimate of the mix** (Sharpe, weakest year, drawdown, average correlation) comes from the alphas' daily
PnL before costs. The platform's own number is after costs and under investability constraints, so it is
lower. It is there to compare "now" with "suggested", not to predict a payment.

## Writing the points (only after my confirmation)

Owner request of 2026-12-08, recorded as an amendment of hard rule 1 in `CLAUDE.md`.

- The button exists only on the newest finished suggestion of a scope, and not on one older than
  `apply.max_age_hours` (72). I must type `APPLY <REGION> D<delay>` exactly.
- The agent then reads the scope again, and sends **one `PATCH /alphas/<id>` per changed alpha whose body is
  only `{"osmosisPoints": n}`** (`null` takes the points away). Lower ones first, then removals, then raises,
  so the scope never holds more than its points on the way.
- The first change is read back before any other is sent. At the end the scope is read again and compared.
  A refusal stops the writing at once; the tab then offers **Put the previous points back**
  (`RESTORE <REGION> D<delay>`).
- The HTTP client enforces it: a PATCH with `osmosisPoints` may carry no other key, the value must be a whole
  number from 1 to 100,000 or `null`, and a read-only client cannot send it at all
  (`src/vault/client/guard.py`). `apply.enabled: false` removes the button's effect altogether.

## The tab

- Four numbers: scopes with a valid allocation (of 3 needed), time to the next lock, the Daily Osmosis Rank of
  the last platform sync, the rule of a scope.
- **Scopes**: submitted alphas, alphas with points, points, state (valid / points missing / too few alphas /
  no points), the last suggestion, a **Suggest points** button. **Read my points from BRAIN** fills the
  points of every scope (read-only).
- One card per scope with the newest suggestion: the mix now / by the rules / suggested, what the AI said, the
  table of alphas (now, rules, AI, suggested, change, why), the alphas left out with the reason, the spread by
  data category, dataset, neutralization, turnover and alpha type, and the apply box.

## What the platform sees

Reads (`GET`) of my alpha list and of daily PnL. Nothing else, until I confirm an apply; then one PATCH per
changed alpha with only its points. No simulation, no submit, no tags. `tests/test_osmosis.py` asserts this.

## Not verified yet

- Built and tested against the fake platform of the tests only. **The PATCH has never been sent to the live
  platform**: its shape is the one of the official `ace_lib.set_alpha_properties(osmosis_points=...)`
  (reference/ace_lib.py; announced on the platform 2026-02-13 and 2026-03-02). The first real apply reads its
  first change back for that reason.
- Whether the platform accepts `settings.region` / `settings.delay` as filters on my alpha list is not
  verified; the lab falls back to the plain submitted list when they are refused, and it ignores items of
  other scopes either way.
- Whether the platform refuses a change that would put a scope above 100,000 points is not known; the lab's
  order (lower, remove, raise) avoids the question.
- The daily PnL the vault can read ends where the platform's in-sample chart ends; the out-of-sample evidence
  is the platform's own `osISSharpeRatio`.
- A newly submitted alpha whose data fields the vault has not analysed yet shows data category "Unknown"
  until the next `vault sync submitted`.
- The limits marked **mine** are starting values, not tuned on anything.
- After an update, restart the dashboard and the agent once: migration 025 adds the table and the column.
