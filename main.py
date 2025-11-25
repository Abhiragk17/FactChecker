from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from fact_checker import ClaimExtractor, FactCheckPipeline, GeminiComparator, WeaviateRetriever
from fact_checker.config import PipelineConfig

app = typer.Typer(add_completion=False)


@app.command()
def run(
    text: Optional[str] = typer.Option(None, "--text", "-t", help="Raw text or claim to fact-check."),
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="Path to file containing text."),
    top_k: int = typer.Option(None, "--top-k", help="Number of evidence chunks to retrieve per claim."),
) -> None:
    """Fact-check input text and output JSON results."""
    payload = text or (file.read_text(encoding="utf-8") if file else None)
    if not payload:
        typer.secho("Provide --text or --file.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    cfg = PipelineConfig()
    pipeline = FactCheckPipeline(
        extractor=ClaimExtractor(),
        retriever=WeaviateRetriever(),
        comparator=GeminiComparator(),
    )
    results = pipeline.run(payload, top_k=top_k or cfg.top_k)
    typer.echo(json.dumps(results, indent=2))


if __name__ == "__main__":
    app()

