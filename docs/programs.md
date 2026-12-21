# Themes, competitions and under-utilised fields

The agent reads what runs on the platform **now** and, while it runs, works for it. When it is over the agent is
back on the focus you set, with nothing to switch off. It is the card "Themes and competitions running now" on
the **Research** tab.

## What it does and does not do

- It reads this vault only: the announcements and the list of your competitions from the last platform sync, and
  the data fields. It makes no new kind of platform call.
- It changes where and with which fields the agent simulates. It never submits, and it never enters you in a
  competition: joining one, and submitting alphas for it, stay with you on the platform.
- It knows only what the announcement says. Rules that are in a FAQ behind your BRAIN sign-in (which alphas
  count, how they are scored) are not known to it.

## What is read

| Kind | From | Read |
|---|---|---|
| Theme | an announcement titled "Launching a new ... theme" | the name, its "Duration" line (first and last day), the line with its requirements (region, delay, universe, "must use underutilized fields"), the multiplier line, and the "Recommended datasets" lists, per region where the announcement gives them so |
| Competition | the list of your competitions (`GET /competitions`, part of the platform sync) | the name and the start and end date; the regions and delays from the announcement that names the competition, when there is one |

A program whose dates could not be read is listed as "dates not read" and never followed. A competition for
which nothing says a region or a delay (the Alpha Quality Project, for example: see `docs/aqp.md`) is listed
without a Follow button, as there is nothing the agent could do differently for it.

Every entry shows its source ("announcement of 2026-12-20"), so you can read the original under Platform >
Messages.

## What following adds

While a followed program runs, on top of your research focus:

1. **Its markets.** Each region and delay it names is researched too, in the universe it names, or else in the
   universe of that region with the most data in the vault. A market with no data fields in the vault is
   skipped, and the card says so ("sync the data fields"). Your own markets stay.
2. **Its field rule.** A theme that asks for under-utilised fields puts the rule below on every market it covers
   (for "any region, delay 1": every delay-1 market of the agent).
3. **Its datasets.** A dataset the theme recommends for a region is drawn `programs.dataset_boost` times as often
   (2 by default) when the agent chooses what to research there.
4. **Its words.** The model that writes hypotheses, and every code-mode session, is told what runs, until when,
   its requirements as announced and its recommended datasets.

The day after its last day all four are gone. The agent notices within `programs.refresh_minutes`, cancels
queued work that belonged only to it, and writes "the agent is back on the focus you set" in its log.

## Follow, stop following

`programs.follow` decides what happens to a program you have not decided on:

- `ask`: it is listed on the tab and nothing changes until you press **Follow**.
- `auto`: it is followed from its first day. **Stop following** takes one out.

The switch "Follow new themes and competitions by itself" on the card is this setting. A decision on one
program (Follow / Stop following) always wins over it. `programs.enabled: false` switches the whole feature off.

## Under-utilised fields only

BRAIN marks some data fields **Underutilized** (the filter on its Data page). The flag comes with each data
field from `GET /data-fields` and is stored as `datafields.underutilized` (1, 0, or empty when the field was
last downloaded before the flag existed).

**Research tab > Research focus > "Use under-utilised fields only"** is your own switch. Everything else in the
focus stays as it is: targets, data categories, neutralizations. With it on, or in a market where a followed
theme asks for it:

- the agent draws only flagged fields, in every lane (probes, style, explorer, research, code mode), and only
  datasets that have one;
- an expression is queued only when **every** data field in it is flagged. The grouping and reference fields
  BRAIN names in its announcement of 2026-12-09 (currency, country, exchange, sector, industry, subindustry,
  market, split, adjfactor) are allowed beside them. Price and volume fields are not: an expression that mixes a
  flagged field with `close` or `volume` is refused, with the reason "focus: close is not an under-utilised
  field";
- queued work that uses another field is cancelled when the rule comes on;
- robustness and universe checks of an alpha you already have are not held back.

This is the strict reading of "must use underutilized fields", and the same rule under which BRAIN does not
count a simulation ("only underutilized data fields and permitted PV1 support fields"). Whether a theme also
accepts an alpha that mixes in other fields is for its FAQ to say; if it does, switch the theme's rule off by
not following it and use your own judgement.

**Flags must be in the vault.** A market whose data fields were last downloaded before 2026-12-21 has no flags.
The tab shows per market how many fields are flagged and how many have no flag yet.

- Your own switch holds at once: with no flags in a market nothing is queued there, and the agent's log says so.
- A theme's rule waits for the flags of a market instead of stopping the agent there.
- In both cases the agent downloads that market's data fields again by itself, in the background, one market at
  a time (the same polite download as for the free list, `quota.free_auto_refresh`).
  `vault sync datafields --full` downloads every market again.
- BRAIN says DEU and GBR fields are not flagged at all. With the rule on, nothing is queued in those regions.

The free list uses the same flag: a simulation is free when all its fields are flagged (plus the support
fields). A field with no flag downloaded yet still goes by "Alphas = 0", as before.

## Settings

```yaml
scope:
  underutilized_only: false   # the switch on the Research tab
programs:
  enabled: true
  follow: ask                 # ask | auto
  dataset_boost: 2.0
  refresh_minutes: 10
```

`programs.on` and `programs.off` hold your decisions on single programs; the buttons write them.

## Code mode and a market named in the goal

A code-mode goal or a research direction that names a market ("EUR TOP800 delay 1", "China", "the USA region") is
run in that market, also when it is outside your research focus, as long as the vault has its data fields. With
no data it stops with the reason instead of running somewhere else. See `docs/codemode.md`.
