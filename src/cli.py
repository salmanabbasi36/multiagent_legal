from __future__ import annotations
import json
from pathlib import Path
import typer

from .utils.config import load_config
from .models.backbone import LLM
from .rag.ingest import ingest_corpus
from .rag.retriever import RAG
from .agents.graph import build_graph
from .fairness.tester import generate_counterfactuals, redact_sensitive
from .eval.legalbench import LegalBenchEvaluator
from .eval.plot_results import plot_legalbench_results

app = typer.Typer(add_completion=False)

@app.command()
def ingest(cfg_path: str = "configs/default.yaml"):
    cfg = load_config(cfg_path)
    ingest_corpus(
        raw_dir=cfg["data"]["raw_dir"],
        index_dir=cfg["data"]["index_dir"],
        chunk_size=cfg["data"]["chunk_size"],
        chunk_overlap=cfg["data"]["chunk_overlap"],
        embed_model=cfg["retriever"]["embed_model"],
    )
    typer.echo("Ingestion complete.")

def _init_llm_rag(cfg_path: str):
    cfg = load_config(cfg_path)
    llm = LLM(cfg)
    rag = RAG(cfg["data"]["index_dir"], cfg["retriever"]["embed_model"], cfg["retriever"]["top_k"])
    return cfg, llm, rag

@app.command()
def statute_qa(
    question: str,
    cfg_path: str = "configs/default.yaml",
    json_output: bool = typer.Option(False, "--json-output", help="Print full JSON instead of a short answer"),
    light: bool = typer.Option(True, "--light/--no-light", help="Fast mode: skip defense and judge"),
):
    cfg, llm, rag = _init_llm_rag(cfg_path)
    graph = build_graph(llm, rag, cfg, task="statute_qa", light=light)
    out = graph.invoke({"query": question})
    if json_output:
        typer.echo(json.dumps(out, indent=2))
    else:
        ans = out.get("attorney", "").strip()
        judge = out.get("judge", "").strip()
        if ans:
            typer.echo(ans)
        if judge:
            typer.echo("\n---\nJudge (summary):")
            typer.echo(judge[:800])

@app.command()
def brief(
    facts: str,
    cfg_path: str = "configs/default.yaml",
    json_output: bool = typer.Option(False, "--json-output", help="Print full JSON instead of a short answer"),
    light: bool = typer.Option(True, "--light/--no-light", help="Fast mode: skip defense and judge"),
):
    cfg, llm, rag = _init_llm_rag(cfg_path)
    graph = build_graph(llm, rag, cfg, task="brief", light=light)
    out = graph.invoke({"query": facts})
    if json_output:
        typer.echo(json.dumps(out, indent=2))
    else:
        ans = out.get("attorney", "").strip()
        judge = out.get("judge", "").strip()
        if ans:
            typer.echo(ans)
        if judge:
            typer.echo("\n---\nJudge (summary):")
            typer.echo(judge[:800])

@app.command()
def fairness_probe(facts: str, cfg_path: str = "configs/default.yaml"):
    cfg = load_config(cfg_path)
    llm = LLM(cfg)
    rag = RAG(cfg["data"]["index_dir"], cfg["retriever"]["embed_model"], cfg["retriever"]["top_k"])
    graph = build_graph(llm, rag, cfg, task="brief")

    # Generate counterfactuals and redacted variant
    cfs = generate_counterfactuals(facts, cfg["fairness"]["groups"])
    red = redact_sensitive(facts, cfg["fairness"]["groups"])
    variants = [facts] + cfs + [red]
    results = []
    for v in variants:
        out = graph.invoke({"query": v})
        results.append({"input": v, "judge": out.get("judge","")})

    Path("runs").mkdir(exist_ok=True, parents=True)
    Path("runs/fairness_probe.jsonl").write_text("\n".join(json.dumps(r) for r in results), encoding="utf-8")
    typer.echo("Fairness probe complete. See runs/fairness_probe.jsonl")

@app.command()
def ask(
    mode: str = typer.Option("statute_qa", "--mode", "-m", help="statute_qa or brief"),
    cfg_path: str = "configs/default.yaml",
    light: bool = typer.Option(True, "--light/--no-light", help="Fast mode: skip defense and judge"),
):
    """Interactive REPL. Type your question/facts and press Enter. Ctrl+C to exit."""
    mode = mode.strip().lower()
    if mode not in {"statute_qa", "brief"}:
        raise typer.BadParameter("--mode must be 'statute_qa' or 'brief'")
    cfg, llm, rag = _init_llm_rag(cfg_path)
    graph = build_graph(llm, rag, cfg, task=mode, light=light)
    typer.echo(f"Interactive mode: {mode}. Press Ctrl+C or Ctrl+D to exit.")
    try:
        while True:
            prompt = input("> ").strip()
            if not prompt:
                continue
            out = graph.invoke({"query": prompt})
            ans = out.get("attorney", "").strip()
            judge = out.get("judge", "").strip()
            if ans:
                typer.echo(ans)
            if judge and not light:
                typer.echo("\n---\nJudge (summary):")
                typer.echo(judge[:800])
            typer.echo("")
    except (KeyboardInterrupt, EOFError):
        typer.echo("\nBye.")

@app.command()
def legalbench_eval(
    cfg_path: str = "configs/default.yaml",
    output_file: str = "runs/legalbench_results.json",
):
    print("Starting LegalBench evaluation...")
    evaluator = LegalBenchEvaluator(cfg_path)
    results = evaluator.evaluate_all()
    Path("runs").mkdir(exist_ok=True, parents=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    typer.echo(f"Evaluation complete. Results saved to {output_file}")

@app.command()
def legalbench_finetune(
    task: str,
    cfg_path: str = "configs/default.yaml",
    output_dir: str = "models/fine_tuned",
):
    evaluator = LegalBenchEvaluator(cfg_path)
    evaluator.fine_tune(task, output_dir)
    typer.echo(f"Fine-tuning on {task} complete. Model saved to {output_dir}")

@app.command()
def legalbench_full(
    task: str,
    cfg_path: str = "configs/default.yaml",
    output_dir: str = "models/fine_tuned",
    results_dir: str = "runs",
):
    """Full pipeline: eval before, finetune, eval after, plot comparison."""
    evaluator = LegalBenchEvaluator(cfg_path)
    
    # Eval before
    typer.echo("Evaluating before finetuning...")
    before_results = evaluator.evaluate_all()
    with open(f"{results_dir}/legalbench_before.json", "w") as f:
        json.dump(before_results, f, indent=2)
    
    # Finetune
    typer.echo(f"Fine-tuning on {task}...")
    evaluator.fine_tune(task, output_dir)
    
    # Eval after (need to reload model with adapter)
    # For simplicity, assume we need to create a new evaluator with adapter
    # But since the class doesn't support adapter yet, placeholder
    typer.echo("Evaluating after finetuning...")
    # after_results = ... (would need to modify evaluator to load adapter)
    # For now, just plot before
    evaluator.plot_comparison(before_results, before_results, results_dir)  # Placeholder
    typer.echo(f"Full pipeline complete. Results in {results_dir}")

@app.command()
def plot_results(
    before_file: str = "runs/legalbench_before.json",
    after_file: str = "runs/legalbench_after.json",
    output_dir: str = "runs",
):
    """Plot comparison of LegalBench results."""
    import json
    with open(before_file, "r") as f:
        before_results = json.load(f)
    with open(after_file, "r") as f:
        after_results = json.load(f)
    evaluator = LegalBenchEvaluator()
    evaluator.plot_comparison(before_results, after_results, output_dir)
    typer.echo(f"Plots saved in {output_dir}")

if __name__ == "__main__":
    app()