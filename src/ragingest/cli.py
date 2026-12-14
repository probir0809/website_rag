"""Command-line entry point: ``ragingest --help``."""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from ragingest.config import RenderMode, SiteConfig, get_settings, resolve_site
from ragingest.observability import setup_observability

app = typer.Typer(
    name="ragingest",
    help="Layout-aware website ingestion pipeline for RAG.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # never dump locals (could contain secrets)
)
sites_app = typer.Typer(help="Inspect site configurations.", no_args_is_help=True)
app.add_typer(sites_app, name="sites")

console = Console()
SiteArg = Annotated[str, typer.Argument(help="Site id (configs/sites/<id>.yaml) or YAML path.")]


def _bootstrap() -> None:
    try:
        settings = get_settings()
    except ValidationError as exc:
        missing = ", ".join(str(e["loc"][0]) for e in exc.errors())
        console.print(f"[red]Invalid or missing settings:[/red] {missing}. Check your .env.")
        raise typer.Exit(code=2) from exc
    setup_observability(settings)


@app.command()
def check() -> None:
    """Verify Qdrant, Gemini and Logfire are reachable and correctly configured."""
    _bootstrap()
    from ragingest.health import run_all

    results = run_all(get_settings())
    table = Table(title="Pre-flight checks")
    table.add_column("Service")
    table.add_column("Status")
    table.add_column("Latency", justify="right")
    table.add_column("Detail")
    for r in results:
        status = "[green]OK[/green]" if r.ok else "[red]FAIL[/red]"
        table.add_row(r.name, status, f"{r.latency_ms:.0f} ms", r.detail)
    console.print(table)
    if not all(r.ok for r in results if r.name != "logfire"):  # logfire is optional
        raise typer.Exit(code=1)


@app.command()
def crawl(
    site: SiteArg,
    max_pages: Annotated[int | None, typer.Option(help="Override crawl.max_pages.")] = None,
    render: Annotated[
        RenderMode | None, typer.Option(help="Override crawl.render (auto|always|never).")
    ] = None,
    follow_links: Annotated[
        bool | None, typer.Option("--follow-links/--no-follow-links", help="Override.")
    ] = None,
) -> None:
    """Discover and fetch a site's pages into data/raw/<site_id>/."""
    _bootstrap()
    from ragingest.discovery.robots import ContentSignalRefusedError, RobotsUnavailableError
    from ragingest.stages.crawl import crawl_site

    settings = get_settings()
    cfg = _load_site_or_exit(site)
    overrides = {
        k: v
        for k, v in {"max_pages": max_pages, "render": render, "follow_links": follow_links}.items()
        if v is not None
    }
    if overrides:
        cfg = cfg.model_copy(update={"crawl": cfg.crawl.model_copy(update=overrides)})

    try:
        report = asyncio.run(crawl_site(cfg, settings))
    except (ContentSignalRefusedError, RobotsUnavailableError) as exc:
        console.print(f"[red]Crawl refused:[/red] {exc}")
        raise typer.Exit(code=3) from exc

    table = Table(title=f"Crawl report: {cfg.site_id}  ({report.duration_s:.1f}s)")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("URLs in sitemap(s)", str(report.sitemap_urls))
    table.add_row("Pages saved", f"[green]{report.pages_saved}[/green]")
    table.add_row("  static HTML", str(report.pages_static))
    table.add_row("  rendered with JS", str(report.pages_rendered))
    table.add_row("Raw HTML", f"{report.html_bytes / 1e6:.1f} MB")
    for reason, n in Counter(report.skipped_urls.values()).most_common():
        table.add_row(f"Skipped: {reason}", str(n))
    for reason, n in report.frontier_rejected.most_common():
        table.add_row(f"Not queued: {reason}", str(n))
    table.add_row("Failed", f"[red]{len(report.failures)}[/red]" if report.failures else "0")
    console.print(table)

    reasons = Table(title="Render decisions")
    reasons.add_column("Reason")
    reasons.add_column("Pages", justify="right")
    for reason, n in report.render_reasons.most_common():
        reasons.add_row(reason, str(n))
    console.print(reasons)
    for f in report.failures[:10]:
        console.print(f"[red]✗[/red] {f.url}: {f.error}")


@app.command()
def parse(site: SiteArg) -> None:
    """Parse saved raw pages into typed layout elements (data/parsed/<site_id>/)."""
    _bootstrap()
    from ragingest.stages.parse import parse_site

    report = parse_site(_load_site_or_exit(site), get_settings())
    table = Table(title=f"Parse report: {report.site_id}  ({report.duration_s:.1f}s)")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Documents parsed", f"[green]{report.documents}[/green]")
    for type_, n in report.elements.most_common():
        table.add_row(f"  {type_} elements", str(n))
    table.add_row("Empty documents", str(len(report.empty_documents)))
    table.add_row("Word recall (mean)", f"{report.mean_recall:.4f}")
    table.add_row("Word precision (mean)", f"{report.mean_precision:.4f}")
    table.add_row("Pages flagged for review", str(len(report.flagged)))
    table.add_row("Failed", f"[red]{len(report.failures)}[/red]" if report.failures else "0")
    console.print(table)
    for q in report.flagged:
        console.print(
            f"[yellow]⚑[/yellow] {q.url}  recall={q.recall} precision={q.precision}"
            + (f" structure={q.structure}" if q.structure else "")
        )
    for f in report.failures[:10]:
        console.print(f"[red]✗[/red] {f.url}: {f.error}")


@app.command()
def clean(site: SiteArg) -> None:
    """Clean parsed documents with generic + site rules (data/clean/<site_id>/)."""
    _bootstrap()
    from ragingest.stages.clean import clean_site

    report = clean_site(_load_site_or_exit(site), get_settings())
    table = Table(title=f"Clean report: {report.site_id}  ({report.duration_s:.1f}s)")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Documents", f"{report.documents_in} → [green]{report.documents_out}[/green]")
    table.add_row("Elements", f"{report.elements_in} → [green]{report.elements_out}[/green]")
    for reason, n in report.elements_dropped.most_common():
        table.add_row(f"  dropped: {reason}", str(n))
    for url, reason in report.documents_dropped.items():
        table.add_row(f"  page dropped: {url}", reason)
    console.print(table)
    console.print(
        f"Review files (one per page, with live links): [bold]{report.review_dir}/[/bold]"
    )


@app.command()
def enrich(site: SiteArg) -> None:
    """Caption images with Gemini using their layout context (data/enriched/<site_id>/)."""
    _bootstrap()
    from ragingest.stages.enrich import enrich_site

    report = asyncio.run(enrich_site(_load_site_or_exit(site), get_settings()))
    table = Table(title=f"Enrich report: {report.site_id}  ({report.duration_s:.1f}s)")
    table.add_column("Images")
    table.add_column("Count", justify="right")
    for status, n in report.images.most_common():
        table.add_row(status, str(n))
    console.print(table)
    console.print(f"Model: {report.caption_model}")
    for src, err in list(report.failures.items())[:10]:
        console.print(f"[red]✗[/red] {src}: {err}")
    console.print(f"Caption review: [bold]{report.review_file}[/bold]")


@app.command()
def chunk(site: SiteArg) -> None:
    """Split enriched documents into structure-first chunks (data/chunks/<site_id>/)."""
    _bootstrap()
    from ragingest.stages.chunk import chunk_site

    report = chunk_site(_load_site_or_exit(site), get_settings())
    table = Table(title=f"Chunk report: {report.site_id}  ({report.duration_s:.1f}s)")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Documents", str(report.documents))
    table.add_row("Chunks", str(report.chunks))
    for name, value in report.tokens.items():
        table.add_row(f"  tokens {name}", f"{value:g}")
    for bucket, n in report.size_buckets.items():
        table.add_row(f"  {bucket} tokens", str(n))
    console.print(table)
    console.print(f"Target {report.target_tokens}, hard cap {report.hard_tokens} tokens")
    for url, n in list(report.over_hard.items())[:10]:
        console.print(f"[yellow]over cap[/yellow] {n} tokens: {url}")
    console.print(f"Chunk review files: [bold]{report.review_dir}/[/bold]")


@app.command()
def index(site: SiteArg) -> None:
    """Embed chunks (Gemini + BM25) and sync them to Qdrant Cloud."""
    _bootstrap()
    from ragingest.index.embedder import QuotaExhaustedError
    from ragingest.stages.index import index_site

    try:
        report = index_site(_load_site_or_exit(site), get_settings())
    except (ValueError, QuotaExhaustedError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    table = Table(title=f"Index report: {report.site_id}  ({report.duration_s:.1f}s)")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row(
        "Collection", f"{report.collection} (alias {get_settings().qdrant_collection_alias})"
    )
    table.add_row("Embedding", f"{report.embedding_model} · {report.embedding_dim}-dim")
    table.add_row("Documents / chunks", f"{report.documents} / {report.chunks}")
    table.add_row("Embedded via API", str(report.embedded_via_api))
    table.add_row("Embedded from cache", str(report.embedded_from_cache))
    table.add_row("Tokens sent to Gemini", str(report.tokens_sent))
    table.add_row("Points uploaded (new/changed)", str(report.points_upserted))
    table.add_row("Points unchanged", str(report.points_unchanged))
    table.add_row("Points deleted", str(report.points_deleted))
    table.add_row("Points for this site", str(report.points_for_site))
    console.print(table)


@app.command()
def run(site: SiteArg) -> None:
    """Run the whole pipeline (crawl → … → index); re-run it to apply site changes."""
    _bootstrap()
    from ragingest.discovery.robots import ContentSignalRefusedError, RobotsUnavailableError
    from ragingest.index.embedder import QuotaExhaustedError
    from ragingest.stages.pipeline import run_pipeline

    try:
        report = asyncio.run(run_pipeline(_load_site_or_exit(site), get_settings()))
    except (ContentSignalRefusedError, RobotsUnavailableError) as exc:
        console.print(f"[red]Crawl refused:[/red] {exc}")
        raise typer.Exit(code=3) from exc
    except (ValueError, QuotaExhaustedError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    crawl, index = report.crawl, report.index
    assert crawl is not None and index is not None
    table = Table(title=f"Pipeline: {report.site_id}  ({report.duration_s:.0f}s)")
    table.add_column("What")
    table.add_column("Result", justify="right")
    for status in ("new", "updated", "unchanged", "deleted", "failed"):
        table.add_row(f"pages {status}", str(crawl.page_status.get(status, 0)))
    if crawl.deletion_skipped:
        table.add_row("[yellow]deletion skipped[/yellow]", crawl.deletion_skipped)
    table.add_row("chunks", str(index.chunks))
    table.add_row("embedding tokens sent", str(index.tokens_sent))
    table.add_row(
        "points uploaded / unchanged / deleted",
        f"{index.points_upserted} / {index.points_unchanged} / {index.points_deleted}",
    )
    table.add_row("stage seconds", ", ".join(f"{k} {v:g}" for k, v in report.stage_seconds.items()))
    console.print(table)
    for url, status in list(crawl.changed_urls.items())[:20]:
        console.print(f"  {status:8} {url}")


@app.command()
def search(
    site: SiteArg,
    query: Annotated[str, typer.Argument(help="Question to search for.")],
    limit: Annotated[int, typer.Option(help="Results to show.")] = 5,
) -> None:
    """Hybrid (dense + BM25) search over one site's chunks, to check retrieval."""
    _bootstrap()
    from ragingest.stages.index import search_site

    hits = search_site(_load_site_or_exit(site), get_settings(), query, limit)
    for rank, hit in enumerate(hits, 1):
        p = hit.payload or {}
        console.print(
            f"[bold]{rank}.[/bold] {hit.score:.3f}  {' > '.join(p.get('heading_path', []))}"
        )
        console.print(f"   [link]{p.get('section_url')}[/link]")
        console.print("   " + " ".join(str(p.get("text", "")).split())[:200])


def _load_site_or_exit(site: str) -> SiteConfig:
    try:
        return resolve_site(site, get_settings().sites_dir)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[red]Invalid site config:[/red] {exc}")
        raise typer.Exit(code=2) from exc


@sites_app.command("list")
def sites_list() -> None:
    """List configured websites."""
    settings = get_settings()
    table = Table(title=f"Sites in {settings.sites_dir}/")
    table.add_column("site_id")
    table.add_column("name")
    table.add_column("base_url")
    for path in sorted(settings.sites_dir.glob("*.yaml")):
        cfg = resolve_site(path.stem, settings.sites_dir)
        table.add_row(cfg.site_id, cfg.name, str(cfg.base_url))
    console.print(table)


@sites_app.command("show")
def sites_show(site: SiteArg) -> None:
    """Validate a site config and print it with all defaults resolved."""
    console.print_json(_load_site_or_exit(site).model_dump_json())


if __name__ == "__main__":
    app()
