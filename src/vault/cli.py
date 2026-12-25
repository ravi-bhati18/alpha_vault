"""`vault` command line."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import nullcontext
from dataclasses import replace
from typing import Optional

import typer

from vault.client import ApiError, AuthError, BrainClient, WriteBlockedError
from vault.config import load_settings
from vault.credentials import CredentialsError
from vault.analysis.analyze import analyze as run_analyze
from vault.jobs.alphas import AlphasJob
from vault.jobs.base import JobContext, run_job
from vault.jobs.catalog import DatafieldsJob, DatasetsJob
from vault.jobs.scope import ScopeError
from vault.jobs.discover import Discovery, write_report
from vault.jobs.platform import DocImagesJob, DocsJob, MessagesJob, PlatformJob
from vault.jobs.sync import DiversityJob, OperatorsJob, SettingsJob, SubmittedJob, reparse_alphas
from vault.logging_setup import setup_logging
from vault.reports import format_section, report_sections, verify_checks
from vault.storage import db
from vault.storage.lock import SyncLocked, sync_lock
from vault.storage.raw import RawArchive

app = typer.Typer(help="BRAIN Research Vault: read-only extractor for WorldQuant BRAIN.", no_args_is_help=True)
logger = logging.getLogger("vault.cli")

FATAL = (AuthError, CredentialsError, WriteBlockedError, ApiError, ScopeError, SyncLocked)


@app.callback()
def main(ctx: typer.Context, verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging.")):
    settings = load_settings()
    log_file = setup_logging(settings.logs_dir, verbose)
    logger.debug("Log file: %s", log_file)
    ctx.obj = settings


@app.command()
def discover(
    ctx: typer.Context,
    instrument_type: Optional[str] = typer.Option(None, help="Scope for the dataset/datafield page."),
    region: Optional[str] = typer.Option(None),
    delay: Optional[int] = typer.Option(None),
    universe: Optional[str] = typer.Option(None),
    probe_limits: bool = typer.Option(False, help="Also try larger page sizes (2 extra requests)."),
    probe_paging: bool = typer.Option(
        False, help="Also test offset caps, date/dataset filters and page sizes (~13 extra requests)."
    ),
    probe_windows: bool = typer.Option(
        False, help="Also test the alpha offset cap, date boundaries and a sharpe filter (~9 extra requests)."
    ),
):
    """Fetch one small page from each endpoint, archive raw JSON and report response shapes."""
    settings = ctx.obj
    d = settings.discover
    scope = {
        "instrumentType": instrument_type or d.get("instrument_type", "EQUITY"),
        "region": region or d.get("region", "USA"),
        "delay": delay if delay is not None else d.get("delay", 1),
        "universe": universe or d.get("universe", "TOP3000"),
    }
    client = BrainClient(settings)
    archive = RawArchive(settings.raw_dir)
    discovery = Discovery(
        client, archive, scope,
        alphas_limit=int(d.get("alphas_limit", 5)),
        datafields_limit=int(d.get("datafields_limit", 20)),
        probe_limits=probe_limits,
        probe_paging=probe_paging,
        probe_windows=probe_windows,
    )
    try:
        report = discovery.run()
    except FATAL as exc:
        typer.secho(f"Stopped: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    except KeyboardInterrupt:
        typer.secho("Interrupted.", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(130)

    path = write_report(report, archive)
    typer.echo(f"\nDiscovery done: {report['requests_made']} requests. Report: {path}\n")
    for probe in report["probes"]:
        status = probe["status"] if probe["ok"] else f"FAILED ({len(probe['failed_attempts'])} attempts)"
        typer.echo(f"{probe['name']:<22} {status}")
        s = probe["summary"]
        for key in ("count", "items_returned", "next", "top_level_keys", "item_keys", "item_status_values",
                    "item_type_values", "dateCreated_range", "dateModified_range", "dataset_ids",
                    "is_sharpe_range", "boundary", "boundary_included"):
            if key in s:
                typer.echo(f"    {key}: {s[key]}")
        if probe["ok"] and probe["params"]:
            typer.echo(f"    params used: {probe['params']}")
        for failed in probe["failed_attempts"]:
            typer.echo(f"    failed {failed['params']}: HTTP {failed['status']} {failed['body'][:120]}")
        if probe["rate_limit"]:
            typer.echo(f"    rate limit: {probe['rate_limit']}")
    if "alpha_list_vs_detail" in report:
        cmp = report["alpha_list_vs_detail"]
        typer.echo(f"\nAlpha list vs detail: only in detail = {cmp['only_in_detail']}")


JOBS = {job.name: job for job in (SettingsJob, OperatorsJob, SubmittedJob, DiversityJob, DatasetsJob,
                                  DatafieldsJob, AlphasJob, DocsJob, MessagesJob, PlatformJob, DocImagesJob)}
# `all` includes datafields: it only downloads datasets that changed (`sync datafields --full` = everything).
ALL_JOBS = list(JOBS)


@app.command()
def sync(
    ctx: typer.Context,
    job: str = typer.Argument(..., help=f"One of: {', '.join(JOBS)}, all; "
                                         "several with commas, e.g. platform,messages,docs"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan; at most one probe request, no writes."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Stop after N rows (testing); next run resumes."),
    full: bool = typer.Option(False, "--full", help="alphas: run the full backfill even after a finished run. "
                                                    "datafields: download every dataset again, not only the changed ones."),
    only: Optional[str] = typer.Option(None, "--only", help="datasets/datafields: REGION[:DELAY[:UNIVERSE]], "
                                                             "e.g. GLB:1:TOPDIV3000 (own resume cursor)."),
    background: bool = typer.Option(False, "--background", help="Started by the agent: never prompts for biometrics, "
                                                                "uses the saved session only."),
):
    """Sync one data type into data/brain.db. Safe to re-run; resumes automatically."""
    settings = ctx.obj
    names = ALL_JOBS if job == "all" else [n.strip() for n in job.split(",") if n.strip()]
    unknown = [n for n in names if n not in JOBS]
    if unknown:
        typer.secho(f"Unknown job {unknown[0]!r}. Choose from: {', '.join(JOBS)}, all", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)

    client = BrainClient(settings, interactive=not background)
    conn = db.connect_readonly(settings.db_path) if dry_run else db.connect(settings.db_path)
    job_ctx = JobContext(client=client, archive=RawArchive(settings.raw_dir), settings=settings,
                         conn=conn, dry_run=dry_run, limit=limit, full=full, only=only, echo=typer.echo)
    lock = nullcontext() if dry_run else sync_lock(settings.data_dir / ".sync.lock")
    try:
        with lock:
            for name in names:
                result = run_job(JOBS[name](job_ctx))
                if result is not None:
                    typer.echo(f"{name}: fetched {result.rows_fetched}, upserted {result.rows_upserted}, "
                               f"{client.request_count - result.requests_at_start} requests")
    except FATAL as exc:
        typer.secho(f"Stopped: {exc}. Progress is saved; re-run to resume.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    except KeyboardInterrupt:
        typer.secho("Interrupted. Progress is saved; re-run to resume.", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(130)
    finally:
        if conn is not None:
            conn.close()


@app.command()
def learn(
    ctx: typer.Context,
    sync_first: bool = typer.Option(True, "--sync/--no-sync", help="Sync submitted and newest alphas first."),
    background: bool = typer.Option(False, "--background", help="Started by the agent: never prompts for biometrics."),
):
    """Learn from your alphas: sync the newest and submitted ones, re-analyse, rebuild your style
    (patterns, field records, scoring model). The running agent picks the result up by itself."""
    from vault.agent import style as style_mod
    from vault.agent.settings import get_path, load_agent_config
    from vault.analysis.analyze import analyze as run_analyze_new

    settings = ctx.obj
    conn = db.connect(settings.db_path)
    try:
        with sync_lock(settings.data_dir / ".sync.lock"):
            if sync_first:
                client = BrainClient(settings, interactive=not background)
                job_ctx = JobContext(client=client, archive=RawArchive(settings.raw_dir), settings=settings,
                                     conn=conn, dry_run=False, limit=None, full=False, echo=typer.echo)
                # Alphas first, then what the platform says (notifications, pyramids, Learn pages, themes).
                for name in ("submitted", "alphas", "platform", "messages", "docs"):
                    result = run_job(JOBS[name](job_ctx))
                    if result is not None:
                        typer.echo(f"{name}: fetched {result.rows_fetched}, upserted {result.rows_upserted}")
            run_analyze_new(conn, only_new=True)
            cfg = get_path(load_agent_config(conn), "style", {}) or {}
            summary = style_mod.build(conn, cfg, echo=typer.echo, recent_count=int(cfg.get("recent_count", 50000)))
    except SyncLocked as exc:
        typer.secho(f"Stopped: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    except FATAL as exc:
        typer.secho(f"Stopped: {exc}. Progress is saved; re-run to resume.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    finally:
        conn.close()
    auc = summary["holdout_auc"]
    new = summary.get("new_field_auc")
    typer.echo(f"Learned {summary['patterns']} patterns and {summary['fields']} field records from {summary['alphas']} alphas "
               f"in {summary['seconds']} s. Rates use {summary['window_rows']} alphas since {summary['since'][:10]} "
               f"({summary['base_rate']:.1%} reached the bar).")
    typer.echo(f"Scoring model on your newest 10%: AUC {auc:.2f}" if auc else "Scoring model: too little data to test.")
    if new:
        typer.echo(f"  on fields it had never seen: AUC {new:.2f} (0.5 = no better than chance)")


@app.command()
def reparse(ctx: typer.Context, job: str = typer.Argument("submitted", help="Alpha job whose raw pages to re-parse "
                                                                           "(submitted or alphas).")):
    """Rebuild alpha rows from archived raw pages after a parser change. No network."""
    settings = ctx.obj
    conn = db.connect(settings.db_path)
    try:
        files, rows = reparse_alphas(conn, settings.raw_dir, job)
    finally:
        conn.close()
    typer.echo(f"reparse {job}: {files} raw files, {rows} alpha rows upserted")


@app.command()
def analyze(ctx: typer.Context):
    """Parse every stored alpha expression into fields / operators / parameters. No network."""
    settings = ctx.obj
    conn = db.connect(settings.db_path)
    try:
        with sync_lock(settings.data_dir / ".sync.lock"):  # one writer at a time
            r = run_analyze(conn)
    except SyncLocked as exc:
        typer.secho(f"Stopped: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    finally:
        conn.close()
    pct = 100 * r.matched_refs / r.field_refs if r.field_refs else 0
    typer.echo(f"analyzed {r.alphas:,} alphas ({r.with_errors} with parse warnings)")
    typer.echo(f"data-field references: {r.field_refs:,}, matched to datafields: {r.matched_refs:,} ({pct:.0f}%)")
    if pct < 90:
        typer.echo("  unmatched ones are mostly fields not downloaded yet; re-run after `vault sync datafields`")
    if r.unknown_operators:
        typer.echo("operators not in the operators table: "
                   + ", ".join(f"{name} ({n})" for name, n in r.unknown_operators))


@app.command()
def report(ctx: typer.Context):
    """Summaries from the local database: alphas by status/region/sharpe, failing checks, coverage. No network."""
    settings = ctx.obj
    conn = db.connect_readonly(settings.db_path)
    if conn is None:
        typer.echo("No database yet. Run `vault sync settings` first.")
        return
    try:
        for section in report_sections(conn):
            typer.echo(format_section(section) + "\n")
    finally:
        conn.close()


@app.command()
def verify(ctx: typer.Context):
    """Compare local counts with platform counts (~10 small read-only requests)."""
    settings = ctx.obj
    conn = db.connect_readonly(settings.db_path)
    if conn is None:
        typer.echo("No database yet. Run `vault sync settings` first.")
        return
    client = BrainClient(settings)
    try:
        with sync_lock(settings.data_dir / ".sync.lock"):
            checks = verify_checks(conn, client, settings.alphas)
    except FATAL as exc:
        typer.secho(f"Stopped: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    finally:
        conn.close()
    colors = {"OK": typer.colors.GREEN, "MISMATCH": typer.colors.RED, "ERROR": typer.colors.RED}
    for c in checks:
        line = f"  {c.status:<9} {c.name:<48} local={c.local}  platform={c.remote}"
        typer.secho(line + (f"  ({c.note})" if c.note else ""), fg=colors.get(c.status))
    bad = [c for c in checks if c.status in ("MISMATCH", "ERROR")]
    typer.echo(f"\n{len(checks) - len(bad)}/{len(checks)} checks without problems")
    if bad:
        raise typer.Exit(1)


@app.command()
def status(ctx: typer.Context):
    """Row counts per table, sync state per job, recent runs. No network."""
    settings = ctx.obj
    if not settings.db_path.exists():
        typer.echo("No database yet. Run `vault sync settings` first.")
        return
    conn = db.connect(settings.db_path)
    try:
        typer.echo("Rows:")
        for table in ("settings_options", "operators", "datasets", "datafields", "alphas",
                      "alpha_stats", "alpha_checks", "diversity_snapshots"):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            typer.echo(f"  {table:<20} {count:>8}")
        typer.echo("\nJobs:")
        for row in conn.execute("SELECT job, status, last_success_at, cursor_json IS NOT NULL AS resumable "
                                "FROM sync_state ORDER BY job"):
            resume = "  (resumable)" if row["resumable"] and row["status"] != "done" else ""
            typer.echo(f"  {row['job']:<12} {row['status']:<12} last success: {row['last_success_at'] or '-'}{resume}")
        typer.echo("\nRecent runs:")
        for row in conn.execute("SELECT * FROM extraction_runs ORDER BY run_id DESC LIMIT 10"):
            typer.echo(f"  #{row['run_id']:<4} {row['job']:<12} {row['status']:<12} {row['started_at'][:19]} "
                       f"req={row['requests']} fetched={row['rows_fetched']} upserted={row['rows_upserted']}"
                       + (f"  error: {row['error'][:120]}" if row["error"] else ""))
    finally:
        conn.close()


# -- alpha agent ---------------------------------------------------------------------------

agent_app = typer.Typer(help="Alpha agent: plan, simulate, refine and screen alphas up to ready-to-submit. "
                             "It never submits.", no_args_is_help=True)
app.add_typer(agent_app, name="agent")


def agent_client(settings, conn, background: bool) -> BrainClient:
    """A client that may start simulations, with the agent's own request rate."""
    from vault.agent.settings import get_path, load_agent_config

    cfg = load_agent_config(conn)
    throttle = replace(settings.throttle,
                       max_per_second=float(get_path(cfg, "simulation.requests_per_second", 2)),
                       max_per_minute=int(get_path(cfg, "simulation.requests_per_minute", 110)))
    interactive = not background and sys.stdin is not None and sys.stdin.isatty()
    return BrainClient(replace(settings, throttle=throttle), allow_simulation=True, interactive=interactive)


@agent_app.command("run")
def agent_run(
    ctx: typer.Context,
    max_sims: Optional[int] = typer.Option(None, "--max-sims", help="Stop after this many simulations (testing)."),
    no_finalize: bool = typer.Option(False, "--no-finalize", help="Skip correlation and platform checks."),
    background: bool = typer.Option(False, "--background", help="Never prompt (used by the dashboard)."),
    super_only: bool = typer.Option(False, "--super-only", help="Only the SuperAlpha lab; no regular alphas."),
):
    """Run the agent until stopped. Respects the daily quota; safe to stop and restart."""
    from vault.agent.engine import Engine

    settings = ctx.obj
    conn = db.connect(settings.db_path)
    try:
        with sync_lock(settings.data_dir / ".agent.lock"):
            engine = Engine(conn, agent_client(settings, conn, background), echo=typer.echo)
            if super_only:
                engine.set_state("super_desired", "run")
            engine.run(max_sims=max_sims, finalize=not no_finalize, regular=not super_only)
    except SyncLocked:
        typer.secho("The agent is already running.", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(1)
    except FATAL as exc:
        typer.secho(f"Stopped: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    except KeyboardInterrupt:
        typer.secho("Interrupted. Running simulations are picked up again on the next start.",
                    fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(130)
    finally:
        conn.close()


def _set_desired(ctx: typer.Context, value: str) -> None:
    conn = db.connect(ctx.obj.db_path)
    try:
        conn.execute("INSERT INTO agent_state(key, value, updated_at) VALUES ('desired', ?, datetime('now')) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at", (value,))
    finally:
        conn.close()
    typer.echo(f"agent: {value} requested")


@agent_app.command("pause")
def agent_pause(ctx: typer.Context):
    """Stop starting new simulations; running ones finish and are collected."""
    _set_desired(ctx, "pause")


@agent_app.command("resume")
def agent_resume(ctx: typer.Context):
    """Continue after a pause."""
    _set_desired(ctx, "run")


@agent_app.command("stop")
def agent_stop(ctx: typer.Context):
    """Ask the running agent to exit."""
    _set_desired(ctx, "stop")


@agent_app.command("report")
def agent_report(ctx: typer.Context, days: int = typer.Option(1, "--days", help="How many quota days back, today included.")):
    """What the agent's simulations found: totals, the best alphas that passed, where results come from. No network."""
    from datetime import datetime, timedelta, timezone

    from vault.agent import reporter
    from vault.agent.settings import get_path, load_agent_config

    conn = db.connect_readonly(ctx.obj.db_path)
    if conn is None:
        typer.echo("No database yet.")
        return
    try:
        offset = float(get_path(load_agent_config(conn, ctx.obj.settings.root), "quota.day_utc_offset_hours", -5))
        today = (datetime.now(timezone.utc) + timedelta(hours=offset)).date().isoformat()
        typer.echo(reporter.markdown(reporter.build(conn, today, days)))
    finally:
        conn.close()


@agent_app.command("status")
def agent_status(ctx: typer.Context):
    """Agent state, today's numbers and the ready list. No network."""
    conn = db.connect_readonly(ctx.obj.db_path)
    if conn is None:
        typer.echo("No database yet.")
        return
    try:
        row = conn.execute("SELECT value FROM agent_state WHERE key = 'heartbeat'").fetchone()
        beat = json.loads(row[0]) if row else {}
        typer.echo(f"agent: {beat.get('status', 'never started')}  (last seen {beat.get('ts', '-')})")
        typer.echo(f"today: {beat.get('sims_today', 0)} / {beat.get('quota', '-')} simulations, "
                   f"{beat.get('active_sims', 0)} batches in flight")
        typer.echo("\nresults by verdict:")
        for verdict, n in conn.execute("SELECT COALESCE(verdict, status), COUNT(*) FROM agent_candidates "
                                       "GROUP BY 1 ORDER BY 2 DESC"):
            typer.echo(f"  {verdict:<14} {n:>7}")
        ready = conn.execute("SELECT alpha_id, region, sharpe, fitness, turnover, self_corr, expression FROM agent_candidates "
                             "WHERE verdict = 'ready' ORDER BY finished_at DESC LIMIT 30").fetchall()
        typer.echo(f"\nready to submit ({len(ready)} shown):")
        for r in ready:
            corr = f"{r[5]:.2f}" if r[5] is not None else "-"
            typer.echo(f"  {r[0]}  {r[1]}  sharpe {r[2]}  fitness {r[3]}  turnover {r[4]}  corr {corr}  {r[6][:70]}")
    finally:
        conn.close()


super_app = typer.Typer(help="SuperAlpha lab: selection expressions counted with Run Selection, combos, simulations. "
                             "It runs inside the agent process and never submits.", no_args_is_help=True)
app.add_typer(super_app, name="super")


def _set_state(ctx: typer.Context, key: str, value: str) -> None:
    conn = db.connect(ctx.obj.db_path)
    try:
        conn.execute("INSERT INTO agent_state(key, value, updated_at) VALUES (?, ?, datetime('now')) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at", (key, value))
    finally:
        conn.close()


@super_app.command("start")
def super_start(ctx: typer.Context):
    """Let the running agent work on SuperAlphas (start it with `vault agent run --super-only` for the lab alone)."""
    _set_state(ctx, "super_desired", "run")
    typer.echo("super lab: run requested (the agent picks it up within seconds)")


@super_app.command("stop")
def super_stop(ctx: typer.Context):
    """Stop starting SuperAlpha simulations; running ones are still collected."""
    _set_state(ctx, "super_desired", "stop")
    typer.echo("super lab: stop requested")


@super_app.command("count")
def super_count(
    ctx: typer.Context,
    selection: str = typer.Argument(..., help="Selection expression, e.g. 'turnover < 0.2 && own'."),
    region: str = typer.Option("USA", "--region"),
    delay: int = typer.Option(1, "--delay"),
    handling: str = typer.Option("POSITIVE", "--handling", help="POSITIVE | NON_ZERO | NON_NAN"),
    limit: int = typer.Option(999, "--limit", help="Selection limit (10..1000)."),
):
    """How many alphas a selection picks (GET /simulations/super-selection; read-only, no simulation)."""
    from vault.agent.superalpha import selection_problem

    problem = selection_problem(selection)
    if problem:
        typer.secho(f"Local check: {problem} (asking the platform anyway)", fg=typer.colors.YELLOW)
    client = BrainClient(ctx.obj)
    params = {"settings.instrumentType": "EQUITY", "settings.region": region.upper(), "settings.delay": delay,
              "selection": selection, "limit": 10, "selectionLimit": limit, "selectionHandling": handling.upper()}
    try:
        body = client.get_json("/simulations/super-selection", params=params)
    except ApiError as exc:
        typer.secho(f"Platform: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)
    typer.echo(f"selected: {body.get('count')}" + (f"   ({body.get('message')})" if body.get("message") else ""))
    for a in body.get("results") or []:
        is_ = a.get("is") or {}
        typer.echo(f"  {a.get('id')}  sharpe {is_.get('sharpe')}  fitness {is_.get('fitness')}  "
                   f"turnover {is_.get('turnover')}  {' '.join(str((a.get('regular') or {}).get('code') or '').split())[:70]}")


@super_app.command("status")
def super_status(ctx: typer.Context):
    """Selections counted, SuperAlphas simulated today and the best ones. No network."""
    conn = db.connect_readonly(ctx.obj.db_path)
    if conn is None:
        typer.echo("No database yet.")
        return
    try:
        row = conn.execute("SELECT value FROM agent_state WHERE key = 'heartbeat'").fetchone()
        sup = (json.loads(row[0]) if row else {}).get("super") or {}
        typer.echo(f"super lab: {sup.get('state', 'not started')}  desired {sup.get('desired', '-')}  "
                   f"today {sup.get('sims_today', 0)}/{sup.get('cap', '-')}  targets {', '.join(sup.get('targets') or [])}")
        typer.echo("selections: " + ", ".join(f"{s} {n}" for s, n in conn.execute(
            "SELECT status, COUNT(*) FROM super_selections GROUP BY 1 ORDER BY 2 DESC")))
        typer.echo("\nbest SuperAlphas (score 1 = platform limits; final = after the correlation penalty):")
        for r in conn.execute("SELECT c.alpha_id, c.region, c.sharpe, c.fitness, c.turnover, c.self_corr, c.prod_corr, "
                              "c.final_score, c.verdict, s.expression FROM super_candidates c JOIN super_selections s "
                              "USING (sel_id) WHERE c.status = 'done' AND COALESCE(c.verdict, '') != 'same_as' ORDER BY c.final_score DESC LIMIT 15"):
            typer.echo(f"  {r[0]}  {r[1]}  sharpe {r[2]}  fitness {r[3]}  turnover {r[4]}  self {r[5]}  prod {r[6]}  "
                       f"final {r[7]}  {r[8]}  {r[9][:60]}")
    finally:
        conn.close()


@agent_app.command("ideate")
def agent_ideate(ctx: typer.Context, n: Optional[int] = typer.Option(None, "--n", help="How many ideas to ask for.")):
    """Ask Claude for new idea templates (one API call; needs ANTHROPIC_API_KEY). Optional."""
    from vault.agent.researcher import ResearcherError, ideate
    from vault.agent.settings import load_agent_config

    conn = db.connect(ctx.obj.db_path)
    try:
        result = ideate(conn, load_agent_config(conn), n)
    except ResearcherError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    finally:
        conn.close()
    typer.echo(f"asked for {result['requested']}, received {result['received']}, accepted {len(result['accepted'])}")
    for idea_id in result["accepted"]:
        typer.echo(f"  + {idea_id}")
    for reason in result["rejected"]:
        typer.echo(f"  - rejected: {reason[:160]}")
    if result["file"]:
        typer.echo(f"saved to {result['file']}; the agent loads it on its next start")


@agent_app.command("plan")
def agent_plan(
    ctx: typer.Context,
    dataset: Optional[str] = typer.Option(None, "--dataset", help="Dataset id; default = the agenda's top choice."),
    region: Optional[str] = typer.Option(None, "--region", help="Limit to one region."),
    offline: bool = typer.Option(False, "--offline", help="Show the playbook plan used when no LLM is reachable (no LLM call)."),
):
    """Print a research plan for one dataset. Simulates nothing (one LLM call, or none with --offline)."""
    from vault.agent.engine import Engine
    from vault.agent.llm import LLMError
    from vault.agent import playbook as pb
    from vault.agent.llm import LLMReply
    from vault.agent.research import PLAN_SCHEMA, SYSTEM_PLAN, shortlist_fields, tidy_expression
    from vault.storage.db import Transaction

    settings = ctx.obj
    conn = db.connect(settings.db_path)
    try:
        engine = Engine(conn, agent_client(settings, conn, True), echo=typer.echo)
        engine.setup()
        r = engine.researcher
        if r is None:
            typer.secho("config/agent.yaml has mode: templates; set mode: research first.", fg=typer.colors.RED, err=True)
            raise typer.Exit(1)
        ranked = [x for x in r._rank_datasets() if (not dataset or x["dataset_id"] == dataset)
                  and (not region or x["target"].combo.region == region)]
        if not ranked:
            typer.secho("No matching dataset within today's caps.", fg=typer.colors.RED, err=True)
            raise typer.Exit(1)
        pick = ranked[0]
        fields = shortlist_fields(conn, pick["target"], pick["dataset_id"], int(r.c("fields_shown", 120)), r.scorer(pick))
        typer.echo(f"Dataset: {pick['dataset_id']} ({pick['name']}) in {pick['target'].combo}")
        typer.echo(f"Why: {pick['why']}")
        typer.echo(f"Usable fields: {len(fields)}. Providers: {', '.join(r.llm.names())}.")
        if offline:
            target = pick["target"]
            group = "industry" if "industry" in target.groups else target.groups[0]
            reply = LLMReply(pb.offline_plan(fields, pick["category"], r.playbook, engine.c("atoms", {}) or {}, group,
                                             int(r.c("hypotheses_per_session", 6)), int(r.c("expressions_per_hypothesis", 5)),
                                             set()), "playbook", 0, provider="offline")
        else:
            prompt, private = r._plan_prompt(pick, fields)
            failed: list[tuple[str, str]] = []
            try:
                reply = r.llm.ask_json(SYSTEM_PLAN, prompt, PLAN_SCHEMA, "plan", private=private, skip=r._over_cap(),
                                       on_error=lambda name, message: failed.append((name, message)))
            except LLMError as exc:
                typer.secho(str(exc), fg=typer.colors.RED, err=True)
                typer.echo("Try `vault llm status --test`, or `vault agent plan --offline` for the playbook plan.")
                raise typer.Exit(1)
            finally:
                with Transaction(conn):
                    for name, message in failed:
                        r._log_call("plan", "", None, message, name)
                        typer.echo(f"  {name} skipped: {message[:150]}")
            with Transaction(conn):
                r._log_call("plan", reply.model, reply, None)
        view = reply.data.get("dataset_view") or {}
        typer.echo(f"\n{reply.provider} ({reply.model}) answered in {reply.duration_ms / 1000:.0f} s "
                   f"({reply.input_tokens} tokens in, {reply.output_tokens} out)")
        typer.echo(f"View: plausibility {view.get('prior')}/5, horizon {view.get('horizon')}. {view.get('mechanism')}")
        for hyp in reply.data.get("hypotheses") or []:
            typer.echo(f"\nHYPOTHESIS: {hyp.get('title')}  [expects {hyp.get('expected_sign')}, {hyp.get('expected_turnover')} turnover]")
            typer.echo(f"  mechanism: {hyp.get('mechanism')}")
            typer.echo(f"  refuted if: {hyp.get('refute_if')}")
            for item in hyp.get("expressions") or []:
                expr = tidy_expression(item.get("expr"))
                error = r.expression_error(expr, pick["target"], pick["dataset_id"])
                typer.echo(f"    {'OK      ' if error is None else 'REJECTED'} {expr}"
                           + (f"   <- {error}" if error else ""))
    finally:
        conn.close()


templates_app = typer.Typer(help="Templates of the nugget lane: import them from the post notes, list them.", no_args_is_help=True)
app.add_typer(templates_app, name="templates")


@templates_app.command("import")
def templates_import(ctx: typer.Context):
    """Rewrite the expressions of notes/airs_template_catalog.md into knowledge/templates_posts.yaml. No network."""
    from vault.agent.template_import import import_catalog

    conn = db.connect(ctx.obj.db_path)
    try:
        result = import_catalog(conn)
    finally:
        conn.close()
    typer.echo(f"{result['read']} catalogue entries, {result['expressions']} expressions -> {result['templates']} templates and "
               f"{result['blends']} two-input blends in {result['file']}")
    for why, n in sorted(result["left_out"].items(), key=lambda kv: -kv[1]):
        typer.echo(f"  left out, {why}: {n}")
    typer.echo("Restart the agent to use them.")


@templates_app.command("list")
def templates_list(ctx: typer.Context):
    """Write docs/templates.md: every template and nugget form in the pipeline, with its results so far. No network."""
    from vault.agent.nuggets import library_markdown

    conn = db.connect(ctx.obj.db_path)
    try:
        text = library_markdown(conn)
    finally:
        conn.close()
    path = ctx.obj.root / "docs" / "templates.md"
    path.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(f"{text.count(chr(10) + '| ') - 2 * text.count('| Id |')} entries written to {path}")


llm_app = typer.Typer(help="LLM providers for the research agent: Claude on your plan, free services, local models.",
                      no_args_is_help=True)
app.add_typer(llm_app, name="llm")


def _claude_cli(ctx: typer.Context):
    from vault.agent.llm import ClaudeCLI
    from vault.agent.settings import get_path, load_file

    cli = ClaudeCLI(get_path(load_file(ctx.obj.root), "research.cli_path") or None)
    if not cli.available():
        typer.secho("Claude CLI not found. Install Claude Code, or set research.cli_path in config/agent.yaml.",
                    fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    return cli


@llm_app.command("login")
def llm_login(ctx: typer.Context):
    """Sign the Claude CLI in with your Claude account (opens your browser). Needed once."""
    import subprocess

    from vault.agent.llm import clean_env

    cli = _claude_cli(ctx)
    typer.echo(f"Using {cli.cli_path}")
    raise typer.Exit(subprocess.call([cli.cli_path, "auth", "login"], env=clean_env()))


def _chain(ctx: typer.Context):
    from vault.agent.llm import build_chain
    from vault.agent.settings import get_path, load_file

    return build_chain(get_path(load_file(ctx.obj.root), "research", {}) or {}, env_file=ctx.obj.root / ".env")


@llm_app.command("status")
def llm_status(ctx: typer.Context, test: bool = typer.Option(False, "--test", help="Also make one tiny call to each configured provider.")):
    """Show every provider in the chain, in order, and whether it is set up."""
    from vault.agent.llm import LLMError

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    working = 0
    for i, provider in enumerate(_chain(ctx).providers, 1):
        ready = provider.available()
        typer.echo(f"{i}. {provider.name:<11} {'set up ' if ready else 'not set up'}  {provider.describe()}")
        if not (test and ready):
            continue
        try:
            reply = provider.ask_json("You output only JSON.", 'Reply with {"ok": true}.', schema, "triage")
            typer.echo(f"   test call worked in {reply.duration_ms / 1000:.1f} s with model {reply.model}")
            working += 1
        except LLMError as exc:
            typer.secho(f"   test call failed: {exc}", fg=typer.colors.RED)
    if test and not working:
        typer.echo("No provider answered. With research.offline_fallback the agent still works from the playbook.")
        raise typer.Exit(1)


@llm_app.command("models")
def llm_models(ctx: typer.Context, provider: str = typer.Argument(..., help="Provider name from research.providers, e.g. gemini.")):
    """List the models a provider offers for your key, and the one `auto` would pick."""
    from vault.agent.llm import LLMError

    match = next((p for p in _chain(ctx).providers if p.name == provider), None)
    if match is None or not hasattr(match, "list_models"):
        typer.secho(f"{provider} is not an API provider in research.providers.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    try:
        for name in match.list_models():
            typer.echo(f"  {name}")
        typer.echo(f"auto picks: {match.pick_model()}")
    except LLMError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


@app.command()
def login(ctx: typer.Context, force: bool = typer.Option(False, "--force", help="Log in again even if the session is still valid.")):
    """Refresh the saved BRAIN session (biometrics in your browser). A running agent picks it up by itself."""
    client = BrainClient(ctx.obj)
    try:
        if force:
            client.auth.login()
        else:
            client.auth.ensure()
    except FATAL as exc:
        typer.secho(f"Login failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.echo(f"Session valid for {client.auth.remaining() / 3600:.1f} h (user {client.auth.state.user_id}).")


@app.command()
def dashboard(
    ctx: typer.Context,
    port: Optional[int] = typer.Option(None, help="Local port. Default: the one named in app.json, else 8765."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the dashboard in your browser."),
):
    """Local dashboard: track the agent and the vault, change settings, start / pause the agent."""
    from vault.dashboard.server import serve
    from vault.update import dashboard_port

    serve(ctx.obj, port=port or dashboard_port(), open_browser=open_browser)


@app.command()
def version():
    """Which version this is, and whether a newer release exists."""
    from vault import update as updater

    info = updater.check()
    typer.echo(f"Alpha Vault {info['installed'] or '(development folder, no version)'}")
    if info["available"]:
        typer.echo(f"Version {info['latest']} is available: run `vault update` (or Update Alpha Vault). {info['page'] or ''}")
    elif info["latest"]:
        typer.echo("This is the latest release.")
    elif info["note"]:
        typer.echo(f"Updates: {info['note']}.")


@app.command()
def update():
    """Install the latest release into this folder. Data, logs, .env and your settings are kept."""
    import requests

    from vault import update as updater

    try:
        updater.update(echo=typer.echo)
    except (updater.UpdateError, requests.RequestException, OSError) as exc:
        typer.secho(f"Not updated: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
