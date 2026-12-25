# AQP lab

Suggests which of your alphas to tag for the **Alpha Quality Project** competition, and writes the description
of each. It is the **AQP** tab of the dashboard.

## What it does and does not do

- It reads this vault only: the list of your competitions from the last platform sync (the cycle and its
  dates), your alphas, their checks, and your own robustness-check verdicts.
- It makes no call to the platform and changes nothing there. Tagging an alpha and pasting its description are
  done by you on the platform. The "I tagged this alpha" box only keeps count on the tab.

## What the lab knows about the competition

Only what the platform told this vault:

- the cycle (for example "Alpha Quality Project December 2026") and its start and end dates;
- the announcement of the cycle: "Tag your best USA Alphas (max 3)". These are the defaults `aqp.region: USA`
  and `aqp.max_tags: 3`.

Which alphas are eligible, and how the competition scores them, is in the competition's FAQ. The FAQ needs your
BRAIN sign-in, so the vault cannot read it. Open it (the tab links to it), paste its text into the box on the
tab, and set the pool from it: submitted alphas, unsubmitted alphas without a failed check, only alphas made
inside the cycle, delay. The pasted text is given to the model together with your alphas.

## How a suggestion is made

1. **The pool.** Your regular alphas in the region that fit what you set. An unsubmitted alpha is in the pool
   only when none of its checks failed.
2. **Measured quality.** Each alpha gets its place inside the pool, from 0 to 1, on Sharpe, fitness, turnover
   (lower is better), drawdown (lower is better), margin, simplicity (fewer operators) and what it kept out of
   sample where the platform reported it. Places inside your own pool only: no limit of the platform is assumed.
   A robustness check of yours that said "submit" adds a little; one that said "drop" halves the score.
3. **The idea.** The best dozen go to a model you allowed to see your alphas (Settings, "sees my alphas"). It
   reads each expression with the meaning of its data fields and rates the idea from 1 to 5: is there an economic
   reason, does the expression implement it plainly, would it hold up. Alpha ids are not sent.
4. **Different ideas.** The picks are chosen one by one; a candidate that shares its data fields with a better
   pick loses up to half of its score.
5. **The descriptions.** For each pick the model writes Idea / Rationale for data used / Rationale for operators
   used, or the form the pasted FAQ asks for. Edit it before you paste it.
   - *What the writer is given:* the expression, each field's description with its data set, category and type, the
     platform's own definition of every operator used, which side is bought (a leading minus turns the sign), and
     what the settings do (neutralization, decay). The idea as the reviewer judged it is passed on.
   - *What it is asked for:* the hypothesis with who is bought and sold and over what horizon; every data field
     named by its id with what it measures; the operators from the inside out with their windows; no performance
     numbers and no praise; 80 to 220 words.
   - *The check:* each text is checked for the three parts, a length of at least 100 characters, every data field
     named, and no talk of results (Sharpe, fitness, backtest ...). A text that misses a check goes back to the
     model with what is wrong, two times at most. A text that still misses a part or is too short is not used:
     the vault's own description stays. A softer point still open is shown under the text.
     These checks are this project's own; they are not rules of the platform or of the competition.

Without a provider that may see your alphas, steps 3 and 5 are skipped: the measured numbers decide and the
description comes from the vault's own rules.

The score is the lab's own (`aqp.idea_weight` sets how much of it is the model's judgement). It is not the
competition's score.
