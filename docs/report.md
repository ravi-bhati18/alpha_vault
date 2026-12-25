# The agent's report

**Alphas tab > Report**, or `vault agent report --days 7` in a terminal.

What the last days of simulations found, readable in a minute. It is the "reporter" of the agent: it reads the
vault and tells you where things stand, so you do not have to page through the lists.

- It counts what is in this vault only. No call to the platform, no call to a model.
- A day is the quota day a simulation was started on (the day the agent counts its 5,000 against).
- Nothing in it is a rule of the platform: every number is a count or a ranking of the agent's own results.

## What it shows

| Part | What it is |
|---|---|
| In short | Simulated (and how many ended in an error), passed every check of the simulation, ready to submit, and a few observations (below). |
| Best alphas that passed every check | The ten with the highest Sharpe, with market, data category and expression. A link opens each on the platform. |
| By data category / By region | Simulated, passed, pass rate and best Sharpe: where results come from. |
| Checks that failed most | The names of the checks with the result FAIL, counted. |
| Errors that stopped simulations | The messages the platform returned for simulations that did not run, counted. |
| Waiting in the queue | What the agent will simulate next, by stage. |

"Passed every check" means no check of the simulation has the result FAIL. Correlation is not part of it: that
is checked only when you press Check corr. "Ready to submit" also passed the overfitting guard and the
correlation checks. The agent never submits.

## The observations

Plain sentences drawn from the counts, each naming the numbers it stands on:

- a fifth or more of the simulations ended in an error;
- the most productive data category (highest pass rate among categories with at least 20 simulations);
- categories with at least 40 simulations and nothing passed;
- the check that failed most;
- alphas passed but none is ready yet;
- the queue is empty;
- nothing was simulated in the period (the agent may be paused, out of quota, signed out, or running the
  SuperAlpha lab only: the top of the page says which).

The limits (20, 40, a fifth) are this project's own choices for when a sentence is worth saying.

## Export

- **Download (.md)** on the report: the same report as a text file.
- **Export CSV** on any list of the Alphas tab: the list as filtered, one row per alpha, with region, universe,
  data category, data set, field, the statistics, verdict, failed checks, tags and the expression.
