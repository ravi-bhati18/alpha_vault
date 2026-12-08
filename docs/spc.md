# SPC lab (Systematic Prediction Challenge)

Built 2026-12-01 from BRAIN's public SPC FAQ (support.worldquantbrain.com, category "Systematic Prediction
Challenge - SPC 2026", 28 articles) and the announcements in `platform_messages`. Nothing here was taken from
an API: the SPC submission page has no documented endpoint, so none is assumed and none is called.

## What SPC is (from the FAQ)

- A monthly competition. I submit **prompts**; BRAIN runs each one on an LLM with web search, on the
  schedule I pick (Daily / Weekly / Monthly / Quarterly). The reply is a portfolio of global stocks.
- All active prompts are combined, each scaled by its weight (0 to 1; 0 = withdrawn). The daily PnL of that
  portfolio, cumulated over the month, is the rank. The PnL resets every month; prompts carry over.
- A submission is: prompt name, prompt text (max 10,000 characters), model family and optional version,
  update frequency, weight, and a **sample output** I produced myself with that model.
- Output: one JSON list, nothing around it. Each element has `company_name`, `ticker`, `isin`, `mic`,
  `confidence_score` (-1 to 1; the sign is long / short), `investment_horizon` (trading days),
  `return_prediction` (positive, for that same horizon, not annualised).
- Status on the submissions page: *Active: Stable Output*, *Warning: Unstable Output* (the run differs
  significantly from my sample), *Failed Validation* (not JSON, wrong format, or more than 32k tokens).
- Stipend eligibility: more than 10 valid PnL days, more than 500 instruments covered, more than 5 of the 14
  segments (3 regions + 11 sectors; a prompt counts for a segment with at least 10 % of its instruments
  there), at most 20 prompts on one instrument. Limits: 50 active prompts, 50 prompt submissions a day.
- Advice in the FAQ: about 50 stocks per prompt, a defined universe, two or three precise factors, no vague
  words, tell the model to search the web, ask for ISIN + MIC and conviction weights, lowest temperature,
  test several times, do the final run in a new chat, keep prompts on different stocks.

The numbers are in `config/rules.yaml` under `spc:` (copied, marked TODO(owner): confirm).

## What the SPC tab does

1. **Library** (`knowledge/spc_prompts.yaml`): 24 theses, each with its own universe, two or three measurable
   factors, what makes a long and a short, and what the horizon is tied to. Together they cover all 14
   segments. "Add 6 prompts" takes the ones that add the most uncovered segments. They are starting points for
   testing, not forecasts.
2. **Prompt text** (`spc.build_prompt`): role, task (50 stocks, 25 long / 25 short), universe, factors,
   process (search the web, dated figures only, sizing rule, horizon per stock, return for that horizon,
   ISIN and MIC looked up and checked), output (JSON only). About 2,600 characters.
3. **Check output** (`spc.check`): paste what the model answered. Problems (it would fail validation): not pure
   JSON, missing keys, confidence outside -1..1, non-positive return, horizon not a whole number, an ISIN whose
   structure or check digit is wrong, a MIC that is not four characters. Warnings: the same weight or the same
   horizon on every stock, duplicates, too few or too many positions.
4. **Two runs** (`spc.stability`): the second valid output is compared with the first. "Stable" = at least
   60 % of the stocks in common. That threshold is mine: BRAIN does not publish how different a run must be
   for "Unstable Output".
5. **Coverage** (`spc.coverage`): instruments, segments, most prompts on one instrument, against the FAQ
   numbers. Regions come from the ISIN country; a sector counts for a prompt aimed at that sector.
6. **Test** (optional): one run on the Gemini API with Google Search and temperature 0, using the free
   `GEMINI_API_KEY`. When Gemini has no key or does not answer (quota, an error), the providers of the Settings
   tab are asked in their order: Claude (the Claude CLI, with its web search and nothing else switched on), then
   the others, which answer **without** web search. The prompt's note says who answered and whether that model
   could search; a run without web search checks the format and the logic, not today's facts, and should not be
   compared for stability with a web-search run. For any other model: run the prompt in that model's own chat
   and paste the reply.
7. **Draft 4 new with AI**: the LLM chain writes theses for the segments that have none yet.

Submitting is manual: Open -> Copy prompt, Copy sample output -> the SPC page on BRAIN. Tick "I submitted this"
to keep track. The model named on the submission must be the one the sample came from.

## Not done

- No reading of the SPC leaderboard or of my submitted prompts (no known endpoint).
- No PnL of a prompt locally: that needs daily prices of global stocks, which the vault does not have.
- The check proves an ISIN is well formed, not that it exists or belongs to that company.
