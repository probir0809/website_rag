"""Command-line entry point: ``ragingest --help``."""

from __future__ import annotations

from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from ragingest.config import get_settings, resolve_site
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
    settings = get_settings()
    try:
        cfg = resolve_site(site, settings.sites_dir)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        console.print(f"[red]Invalid site config:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    console.print_json(cfg.model_dump_json())


if __name__ == "__main__":
    app()
