import argparse
import json
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent


ORIGINAL_MEDIUM = {
    "MemOS": {
        "recall": 79.60,
        "weighted_recall": 83.52,
        "target_accuracy": 68.55,
        "weighted_accuracy": 37.51,
        "fmr": 50.58,
        "f1": 73.65,
        "update_correct": 61.46,
        "update_hallucination": 0.60,
        "update_omission": 37.94,
        "qa_correct": 61.82,
        "qa_hallucination": 16.73,
        "qa_omission": 21.45,
    },
    "Zep": {
        "recall": None,
        "weighted_recall": None,
        "target_accuracy": None,
        "weighted_accuracy": None,
        "fmr": None,
        "f1": None,
        "update_correct": 51.55,
        "update_hallucination": 0.75,
        "update_omission": 47.70,
        "qa_correct": 51.05,
        "qa_hallucination": 22.09,
        "qa_omission": 26.86,
    },
    "Mem0": {
        "recall": 31.83,
        "weighted_recall": 45.01,
        "target_accuracy": 81.74,
        "weighted_accuracy": 60.88,
        "fmr": 57.31,
        "f1": 45.80,
        "update_correct": 25.50,
        "update_hallucination": 0.45,
        "update_omission": 74.02,
        "qa_correct": 53.02,
        "qa_hallucination": 19.17,
        "qa_omission": 27.81,
    },
    "Supermemory": {
        "recall": 41.53,
        "weighted_recall": 64.76,
        "target_accuracy": 90.32,
        "weighted_accuracy": 60.83,
        "fmr": 51.77,
        "f1": 56.90,
        "update_correct": 16.37,
        "update_hallucination": 1.15,
        "update_omission": 82.47,
        "qa_correct": 54.07,
        "qa_hallucination": 22.24,
        "qa_omission": 23.69,
    },
    "Memobase": {
        "recall": 14.55,
        "weighted_recall": 25.88,
        "target_accuracy": 92.24,
        "weighted_accuracy": 32.29,
        "fmr": 80.78,
        "f1": 25.13,
        "update_correct": 5.20,
        "update_hallucination": 0.55,
        "update_omission": 94.25,
        "qa_correct": 35.33,
        "qa_hallucination": 29.97,
        "qa_omission": 34.71,
    },
}

ORIGINAL_MEDIUM["Mem0-Graph"] = {
    "recall": 31.55,
    "weighted_recall": 45.80,
    "target_accuracy": 82.82,
    "weighted_accuracy": 56.43,
    "fmr": 56.49,
    "f1": 45.71,
    "update_correct": 28.85,
    "update_hallucination": 0.45,
    "update_omission": 70.70,
    "qa_correct": 53.51,
    "qa_hallucination": 19.06,
    "qa_omission": 27.43,
}


FRAME_NAMES = {
    "gemma4-e4b": "Gemma4-E4B local",
    "memzero-local": "Mem0 local",
    "memzero": "Mem0",
    "memzero-graph": "Mem0-Graph",
    "memos": "MemOS",
    "memobase": "Memobase",
    "zep": "Zep",
    "supermemory": "Supermemory",
    "supermemory-local": "Supermemory local",
}


def pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}%"


def delta(current: float | None, original: float | None) -> str:
    if current is None or original is None:
        return "-"
    value = current - original
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f} pp"


def stat_to_metrics(stat: dict) -> dict:
    score = stat["overall_score"]
    integrity = score["memory_integrity"]
    accuracy = score["memory_accuracy"]
    update = score["memory_update"]
    qa = score["question_answering"]
    return {
        "recall": integrity.get("recall(all)", 0) * 100,
        "weighted_recall": integrity.get("weighted_recall(all)", 0) * 100,
        "target_accuracy": accuracy.get("target_accuracy(all)", 0) * 100,
        "weighted_accuracy": accuracy.get("weighted_accuracy(all)", 0) * 100,
        "fmr": accuracy.get("interference_accuracy(all)", 0) * 100,
        "f1": score.get("memory_extraction_f1", 0) * 100,
        "update_correct": update.get("correct_update_memory_ratio(all)", 0) * 100,
        "update_hallucination": update.get("hallucination_update_memory_ratio(all)", 0) * 100,
        "update_omission": update.get("omission_update_memory_ratio(all)", 0) * 100,
        "qa_correct": qa.get("correct_qa_ratio(all)", 0) * 100,
        "qa_hallucination": qa.get("hallucination_qa_ratio(all)", 0) * 100,
        "qa_omission": qa.get("omission_qa_ratio(all)", 0) * 100,
        "add_minutes": score["time_consuming"].get("add_dialogue_duration_time", 0),
        "search_minutes": score["time_consuming"].get("search_memory_duration_time", 0),
        "total_minutes": score["time_consuming"].get("total_duration_time", 0),
        "records": {
            "integrity": len(stat.get("memory_integrity_records", [])),
            "accuracy": len(stat.get("memory_accuracy_records", [])),
            "update": len(stat.get("memory_update_records", [])),
            "qa": len(stat.get("question_answering_records", [])),
        },
    }


def load_stat(frame: str, version: str) -> dict | None:
    path = EVAL_DIR / "results" / f"{frame}-{version}" / f"{frame}_eval_stat_result.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"frames": []}


def comparison_rows(metrics_by_name: dict[str, dict]) -> str:
    rows = [
        "| System | Scope | Recall | Weighted Recall | Target Acc | Weighted Acc | FMR | F1 | Update C | QA C |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in metrics_by_name.items():
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    "Gemma4-E4B run",
                    pct(metrics["recall"]),
                    pct(metrics["weighted_recall"]),
                    pct(metrics["target_accuracy"]),
                    pct(metrics["weighted_accuracy"]),
                    pct(metrics["fmr"]),
                    pct(metrics["f1"]),
                    pct(metrics["update_correct"]),
                    pct(metrics["qa_correct"]),
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def original_rows() -> str:
    rows = [
        "| System | Recall | Weighted Recall | Target Acc | Weighted Acc | FMR | F1 | Update C | QA C |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in ORIGINAL_MEDIUM.items():
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    pct(metrics["recall"]),
                    pct(metrics["weighted_recall"]),
                    pct(metrics["target_accuracy"]),
                    pct(metrics["weighted_accuracy"]),
                    pct(metrics["fmr"]),
                    pct(metrics["f1"]),
                    pct(metrics["update_correct"]),
                    pct(metrics["qa_correct"]),
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def delta_rows(metrics_by_name: dict[str, dict]) -> str:
    rows = [
        "| System | Recall Delta | Weighted Recall Delta | F1 Delta | Update C Delta | QA C Delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in metrics_by_name.items():
        original_name = "Mem0" if name == "Mem0 local" else name
        original = ORIGINAL_MEDIUM.get(original_name)
        if not original:
            continue
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    delta(metrics["recall"], original["recall"]),
                    delta(metrics["weighted_recall"], original["weighted_recall"]),
                    delta(metrics["f1"], original["f1"]),
                    delta(metrics["update_correct"], original["update_correct"]),
                    delta(metrics["qa_correct"], original["qa_correct"]),
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def baseline_summary_rows(metrics_by_name: dict[str, dict]) -> str:
    metric_keys = [
        ("recall", "Recall"),
        ("weighted_recall", "Weighted Recall"),
        ("f1", "F1"),
        ("update_correct", "Update C"),
        ("qa_correct", "QA C"),
    ]
    rows = [
        "| Metric | Gemma4-E4B local | Original Best | Original Mean | Delta vs Best | Delta vs Mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    gemma = metrics_by_name.get("Gemma4-E4B local")
    if not gemma:
        rows.append("| - | - | - | - | - | - |")
        return "\n".join(rows)

    for key, label in metric_keys:
        values = [metrics[key] for metrics in ORIGINAL_MEDIUM.values() if metrics.get(key) is not None]
        best = max(values) if values else None
        mean = sum(values) / len(values) if values else None
        rows.append(
            "| "
            + " | ".join(
                [
                    label,
                    pct(gemma.get(key)),
                    pct(best),
                    pct(mean),
                    delta(gemma.get(key), best),
                    delta(gemma.get(key), mean),
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def skipped_rows(manifest: dict) -> str:
    rows = ["| Frame | Version | Status | Reason |", "| --- | --- | --- | --- |"]
    for item in manifest.get("frames", []):
        if item.get("status") in {"completed", "existing"}:
            continue
        rows.append(
            f"| {item.get('frame')} | {item.get('version')} | {item.get('status')} | "
            f"{item.get('reason') or item.get('returncode') or ''} |"
        )
    if len(rows) == 2:
        rows.append("| - | - | - | No skipped frames in manifest |")
    return "\n".join(rows)


def record_rows(metrics_by_name: dict[str, dict]) -> str:
    rows = [
        "| System | Integrity | Accuracy | Update | QA | Add min | Search min | Total min |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in metrics_by_name.items():
        records = metrics["records"]
        rows.append(
            f"| {name} | {records['integrity']} | {records['accuracy']} | {records['update']} | "
            f"{records['qa']} | {metrics['add_minutes']:.2f} | {metrics['search_minutes']:.2f} | "
            f"{metrics['total_minutes']:.2f} |"
        )
    return "\n".join(rows)


def completed_system_summary(metrics_by_name: dict[str, dict]) -> str:
    if not metrics_by_name:
        return "none"
    return ", ".join(metrics_by_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=EVAL_DIR / "reports/gemma4-e4b-medium-user1-matrix-manifest.json")
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "reports/gemma4-e4b-memory-system-comparison.md")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    metrics_by_name = {}

    for item in manifest.get("frames", []):
        if item.get("status") not in {"completed", "existing"}:
            continue
        frame = item["frame"]
        version = item["version"]
        stat = load_stat(frame, version)
        if stat:
            metrics_by_name[FRAME_NAMES.get(frame, frame)] = stat_to_metrics(stat)

    if not metrics_by_name:
        stat = load_stat("gemma4-e4b", "gemma4-e4b-medium-user1-fullsessions")
        if stat:
            metrics_by_name["Gemma4-E4B local"] = stat_to_metrics(stat)

    body = f"""# Gemma4-E4B Memory System Comparison

## Scope

- Dataset: `data/HaluMem-Medium.jsonl`
- Current runnable scope: first user, all 65 sessions
- Answer model for Gemma4-E4B runs: local `gemma-4-E4B-it-MLX-8bit` via oMLX
- Judge: GPT-5.5, streaming Responses API. MemOS final scoring used the user-provided API key with the Codex-configured base URL.
- Original baseline source: `README.md` HaluMem-Medium tables

## Gemma4-E4B Runs

{comparison_rows(metrics_by_name)}

## Run Size And Timing

{record_rows(metrics_by_name)}

## Original README Baseline

These are the project README's HaluMem-Medium results for the original large-model memory-system evaluation.

{original_rows()}

## Delta Against Original README Baseline

Positive deltas are better for Recall, Weighted Recall, F1, Update C, and QA C.

{delta_rows(metrics_by_name)}

## Interpretation

- MemOS local produced the strongest extraction and update scores in this run, with the highest Recall, Weighted Recall, F1, Update Correct, and QA Correct among the completed local systems.
- Mem0 local, Mem0-Graph, and Supermemory local kept very high target-memory accuracy, but their update and QA scores were lower than MemOS local.
- Memobase local was conservative: it had the highest false-memory resistance among the completed local systems, but the weakest recall, update, and QA scores.
- Compared with the README's original large-model baseline, several Gemma4-E4B local runs improved extraction F1, but QA Correct and Update Correct were lower. Treat this as directional because the current run is one user with all 65 sessions, while the README table is the original HaluMem-Medium benchmark summary.

## Frames Not Run In Current Environment

{skipped_rows(manifest)}

## Notes

- Completed local memory-system runs: {completed_system_summary(metrics_by_name)}.
- The cloud-hosted adapters for Mem0, Zep, and Supermemory were not used because this run intentionally avoided memory-system cloud keys.
- This report does not treat skipped cloud adapters as failed model results; it records them as out of scope for the local-only setup.
- The original README baseline appears to be full HaluMem-Medium system results, while the current Gemma4-E4B run is a one-user full-session run. Compare directionally, not as a full benchmark replacement.

## Reproduction Command

Regenerate this report from the saved stat files:

```bash
uv run python eval/write_gemma4_e4b_comparison_report.py \\
  --manifest eval/reports/gemma4-e4b-medium-user1-matrix-manifest.json \\
  --output eval/reports/gemma4-e4b-memory-system-comparison.md
```
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(body, encoding="utf-8")
    print(f"Comparison report written to {args.output}")


if __name__ == "__main__":
    main()
