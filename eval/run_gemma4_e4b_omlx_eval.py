import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_OMLX = Path("/Users/qiang/arika/.venv-omlx/bin/omlx")
DEFAULT_MODEL = Path("/Users/qiang/.omlx/models/gemma-4-E4B-it-MLX-8bit")
DEFAULT_BASE = Path("/Users/qiang/.omlx-halumem-gemma4-e4b")
FRAMES = ["memzero-local", "memzero", "memzero-graph", "zep", "memos", "memobase", "supermemory", "supermemory-local", "gemma4-e4b"]
FRAME_MODULES = {
    "memzero-local": ["mem0", "qdrant_client"],
    "memzero": ["mem0"],
    "memzero-graph": ["mem0"],
    "zep": ["zep_cloud"],
    "memos": [],
    "memobase": ["memobase", "psycopg2", "sqlalchemy"],
    "supermemory": ["supermemory"],
    "supermemory-local": ["supermemory"],
    "gemma4-e4b": [],
}
FRAME_ENV = {
    "memzero-local": [],
    "memzero": ["MEM0_API_KEY"],
    "memzero-graph": [],
    "zep": ["ZEP_API_KEY"],
    "memos": ["MEMOS_URL"],
    "memobase": [
        "MEMOBASE_PROJECT_URL",
        "MEMOBASE_PROJECT_TOKEN",
        "MEMOBASE_DB_HOST",
        "MEMOBASE_DB_PORT",
        "MEMOBASE_DB_USER",
        "MEMOBASE_DB_PASSWORD",
        "MEMOBASE_DB_NAME",
    ],
    "supermemory": ["SUPERMEMORY_API_KEY"],
    "supermemory-local": [],
    "gemma4-e4b": [],
}


def load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def run(
    cmd: list[str],
    *,
    cwd: Path = EVAL_DIR,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, env=env, check=check)


def ensure_single_model_dir(base_dir: Path, model_path: Path) -> Path:
    model_dir = base_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    link_path = model_dir / model_path.name

    if link_path.exists() or link_path.is_symlink():
        if link_path.is_symlink() and Path(os.readlink(link_path)) == model_path:
            return model_dir
        if link_path.is_dir() and not link_path.is_symlink():
            raise RuntimeError(f"{link_path} exists and is not a symlink")
        link_path.unlink()

    link_path.symlink_to(model_path)
    return model_dir


def wait_for_port_release(host: str, port: int, timeout_s: int = 30) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            requests.get(f"http://{host}:{port}/health", timeout=1)
        except requests.RequestException:
            return
        time.sleep(0.5)
    raise TimeoutError(f"Port {port} still responds after {timeout_s}s")


def wait_for_health(host: str, port: int, timeout_s: int = 240) -> None:
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        try:
            response = requests.get(f"http://{host}:{port}/health", timeout=5)
            if response.status_code < 500:
                return
            last_error = response.text
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"oMLX did not become healthy on {host}:{port}: {last_error}")


def smoke_chat(host: str, port: int, model: str) -> None:
    models = requests.get(f"http://{host}:{port}/v1/models", timeout=30)
    models.raise_for_status()
    model_ids = [item["id"] for item in models.json().get("data", [])]
    if model not in model_ids:
        raise RuntimeError(f"Expected model {model!r}, got {model_ids!r}")

    response = requests.post(
        f"http://{host}:{port}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Return exactly: OK"}],
            "temperature": 0,
            "max_tokens": 8,
        },
        timeout=180,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    print(f"Smoke completion: {content!r}")


def check_disk_space(path: Path, min_free_gb: float, force: bool = False) -> None:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb and not force:
        raise RuntimeError(
            f"Only {free_gb:.2f} GiB free at {path}. "
            f"Need at least {min_free_gb:.2f} GiB; pass --force-low-disk to override."
        )
    print(f"Disk free at {path}: {free_gb:.2f} GiB")


def preflight_memos(env: dict[str, str]) -> None:
    memos_url = env.get("MEMOS_URL")
    if not memos_url:
        raise RuntimeError("MEMOS_URL is required for --frame memos")

    try:
        response = requests.get(memos_url.rstrip("/") + "/health", timeout=5)
        print(f"MemOS health probe: HTTP {response.status_code}")
    except requests.RequestException as exc:
        raise RuntimeError(f"MemOS service is not reachable at {memos_url}: {exc}") from exc


def preflight_frame(frame: str, env: dict[str, str]) -> None:
    missing_env = [name for name in FRAME_ENV.get(frame, []) if not env.get(name)]
    missing_modules = [name for name in FRAME_MODULES.get(frame, []) if importlib.util.find_spec(name) is None]

    problems = []
    if missing_env:
        problems.append(f"missing required environment variables: {', '.join(missing_env)}")
    if missing_modules:
        problems.append(f"missing Python modules: {', '.join(missing_modules)}")
    if problems:
        raise RuntimeError(f"{frame} " + "; ".join(problems))

    if frame == "memos":
        preflight_memos(env)


def start_omlx(args: argparse.Namespace, log_path: Path) -> subprocess.Popen:
    model_dir = ensure_single_model_dir(args.base_dir, args.model_path)
    paged_ssd = args.base_dir / "paged-ssd"
    paged_ssd.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(args.omlx_bin),
        "serve",
        "--model-dir",
        str(model_dir),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--log-level",
        args.log_level,
        "--max-concurrent-requests",
        str(args.max_concurrent_requests),
        "--base-path",
        str(args.base_dir),
        "--paged-ssd-cache-dir",
        str(paged_ssd),
        "--paged-ssd-cache-max-size",
        args.paged_ssd_cache_max_size,
        "--hot-cache-max-size",
        args.hot_cache_max_size,
    ]

    log_file = log_path.open("a", encoding="utf-8")
    print(f"$ {' '.join(cmd)} > {log_path} 2>&1")
    process = subprocess.Popen(
        cmd,
        cwd=str(EVAL_DIR),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    process._halumem_log_file = log_file  # type: ignore[attr-defined]
    return process


def stop_omlx(process: subprocess.Popen | None, host: str, port: int) -> None:
    if process and process.poll() is None:
        print(f"Stopping oMLX pid={process.pid}")
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)

    log_file = getattr(process, "_halumem_log_file", None)
    if log_file:
        log_file.close()

    wait_for_port_release(host, port)


def make_subset(data_path: Path, limit_users: int, output_path: Path) -> Path:
    if limit_users <= 0:
        return data_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with data_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            dst.write(line)
            count += 1
            if count >= limit_users:
                break
    if count == 0:
        raise RuntimeError(f"No JSONL records found in {data_path}")
    print(f"Wrote {count} users to {output_path}")
    return output_path


def load_stat_result(frame: str, version: str) -> dict:
    path = EVAL_DIR / "results" / f"{frame}-{version}" / f"{frame}_eval_stat_result.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_overall_score(frame: str, version: str) -> dict:
    return load_stat_result(frame, version)["overall_score"]


def pct(value) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def write_report(args: argparse.Namespace, version: str, started_at: str, finished_at: str) -> Path:
    stat_result = load_stat_result(args.frame, version)
    score = stat_result["overall_score"]
    report_dir = EVAL_DIR / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{version}.md"

    memory_integrity = score["memory_integrity"]
    memory_accuracy = score["memory_accuracy"]
    memory_update = score["memory_update"]
    qa = score["question_answering"]
    timing = score["time_consuming"]

    body = f"""# HaluMem Gemma4-E4B oMLX Evaluation

- Version: `{version}`
- Frame: `{args.frame}`
- Dataset: `{args.data_path}`
- User limit: `{args.limit_users if args.limit_users else 'all'}`
- Max extracted memories/session: `{args.max_extracted_memories_per_session}`
- Started: `{started_at}`
- Finished: `{finished_at}`

## System Under Test

- Memory backend: `{args.frame}`
- Answer model: `{args.model_path.name}`
- Answer endpoint: `http://{args.host}:{args.port}/v1`
- oMLX restart policy: started before adapter run, stopped and port-verified before scoring

## Judge

- Model source: Codex config
- Model override: `{os.getenv('JUDGE_OPENAI_MODEL', 'Codex config model')}`
- Wire API: Responses API when configured by Codex
- Streaming: `true`

## Scores

| Area | Metric | Value |
| --- | --- | ---: |
| Memory Extraction | Recall(all) | {pct(memory_integrity.get('recall(all)'))} |
| Memory Extraction | Weighted Recall(all) | {pct(memory_integrity.get('weighted_recall(all)'))} |
| Memory Extraction | Target Accuracy(all) | {pct(memory_accuracy.get('target_accuracy(all)'))} |
| Memory Extraction | Weighted Accuracy(all) | {pct(memory_accuracy.get('weighted_accuracy(all)'))} |
| Memory Extraction | False Memory Resistance(all) | {pct(memory_accuracy.get('interference_accuracy(all)'))} |
| Memory Extraction | F1 | {pct(score.get('memory_extraction_f1'))} |
| Memory Update | Correct(all) | {pct(memory_update.get('correct_update_memory_ratio(all)'))} |
| Memory Update | Hallucination(all) | {pct(memory_update.get('hallucination_update_memory_ratio(all)'))} |
| Memory Update | Omission(all) | {pct(memory_update.get('omission_update_memory_ratio(all)'))} |
| QA | Correct(all) | {pct(qa.get('correct_qa_ratio(all)'))} |
| QA | Hallucination(all) | {pct(qa.get('hallucination_qa_ratio(all)'))} |
| QA | Omission(all) | {pct(qa.get('omission_qa_ratio(all)'))} |

## Evaluation Records

| Record Type | Count |
| --- | ---: |
| Memory Integrity | {len(stat_result.get('memory_integrity_records', []))} |
| Memory Accuracy | {len(stat_result.get('memory_accuracy_records', []))} |
| Memory Update | {len(stat_result.get('memory_update_records', []))} |
| QA | {len(stat_result.get('question_answering_records', []))} |

## Timing

| Metric | Minutes |
| --- | ---: |
| Add dialogue | {timing.get('add_dialogue_duration_time', 0):.2f} |
| Search memory | {timing.get('search_memory_duration_time', 0):.2f} |
| Total | {timing.get('total_duration_time', 0):.2f} |
"""
    report_path.write_text(body, encoding="utf-8")
    return report_path


def python_cmd() -> list[str]:
    uv = shutil.which("uv")
    if uv:
        return [uv, "run", "python"]
    return [sys.executable]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", choices=FRAMES, default="gemma4-e4b")
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--version", default="")
    parser.add_argument("--limit-users", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--pref-top-k", type=int, default=6)
    parser.add_argument("--skip-adapter", action="store_true")
    parser.add_argument("--skip-scoring", action="store_true")
    parser.add_argument("--keep-omlx-running", action="store_true")
    parser.add_argument("--omlx-bin", type=Path, default=DEFAULT_OMLX)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50634)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--max-concurrent-requests", type=int, default=1)
    parser.add_argument("--paged-ssd-cache-max-size", default="80GB")
    parser.add_argument("--hot-cache-max-size", default="8GB")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--force-low-disk", action="store_true")
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--max-questions-per-session", type=int, default=0)
    parser.add_argument("--max-extracted-memories-per-session", type=int, default=6)
    args = parser.parse_args()

    load_env_file(EVAL_DIR / ".env")
    load_env_file(REPO_ROOT / ".env")
    load_env_file(REPO_ROOT / ".env copy")

    if not args.data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data_path}")
    if not args.omlx_bin.exists():
        raise FileNotFoundError(f"oMLX binary not found: {args.omlx_bin}")
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model path not found: {args.model_path}")
    if not args.skip_adapter:
        check_disk_space(args.base_dir, args.min_free_gb, args.force_low_disk)
        preflight_frame(args.frame, os.environ.copy())

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = args.version or f"gemma4-e4b-{args.frame}-{timestamp}"
    run_dir = EVAL_DIR / "runs" / version
    run_dir.mkdir(parents=True, exist_ok=True)
    data_path = make_subset(args.data_path, args.limit_users, run_dir / "input.jsonl")
    started_at = datetime.now(timezone.utc).isoformat()

    omlx_process = None
    try:
        if not args.skip_adapter:
            wait_for_port_release(args.host, args.port, timeout_s=3)
            omlx_process = start_omlx(args, run_dir / "omlx.log")
            wait_for_health(args.host, args.port)
            smoke_chat(args.host, args.port, args.model_path.name)

            env = os.environ.copy()
            env.update(
                {
                    "OPENAI_BASE_URL": f"http://{args.host}:{args.port}/v1",
                    "OPENAI_API_KEY": env.get("OPENAI_API_KEY", "local-omlx"),
                    "OPENAI_MODEL": args.model_path.name,
                    "OPENAI_TEMPERATURE": env.get("ANSWER_OPENAI_TEMPERATURE", "0"),
                    "OPENAI_MAX_TOKENS": env.get("ANSWER_OPENAI_MAX_TOKENS", "2048"),
                    "OPENAI_TIMEOUT": env.get("ANSWER_OPENAI_TIMEOUT", "600"),
                }
            )

            if args.frame == "memzero-local":
                adapter_cmd = [
                    "eval_memzero_local.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--user-num",
                    str(args.limit_users if args.limit_users > 0 else 20),
                    "--max-sessions",
                    str(args.max_sessions),
                    "--max-questions-per-session",
                    str(args.max_questions_per_session),
                    "--max-extracted-memories-per-session",
                    str(args.max_extracted_memories_per_session),
                ]
            elif args.frame == "memzero":
                adapter_cmd = [
                    "eval_memzero.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--max-workers",
                    str(args.max_workers),
                    "--max-sessions",
                    str(args.max_sessions),
                    "--max-questions-per-session",
                    str(args.max_questions_per_session),
                ]
            elif args.frame == "memzero-graph":
                adapter_cmd = [
                    "eval_memzero_graph.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--user-num",
                    str(args.limit_users if args.limit_users > 0 else 20),
                    "--max-sessions",
                    str(args.max_sessions),
                    "--max-questions-per-session",
                    str(args.max_questions_per_session),
                    "--max-extracted-memories-per-session",
                    str(args.max_extracted_memories_per_session),
                ]
            elif args.frame == "zep":
                adapter_cmd = [
                    "eval_zep.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--max-workers",
                    str(args.max_workers),
                    "--run-task",
                    "add",
                ]
                run(python_cmd() + adapter_cmd, env=env)
                adapter_cmd = [
                    "eval_zep.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--max-workers",
                    str(args.max_workers),
                    "--run-task",
                    "search",
                ]
            elif args.frame == "memos":
                adapter_cmd = [
                    "eval_memos.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--pref-top-k",
                    str(args.pref_top_k),
                    "--max-workers",
                    str(args.max_workers),
                    "--max-sessions",
                    str(args.max_sessions),
                    "--max-questions-per-session",
                    str(args.max_questions_per_session),
                ]
            elif args.frame == "memobase":
                adapter_cmd = [
                    "eval_memobase.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--max-token-size",
                    str(args.top_k * 25),
                    "--max-workers",
                    str(args.max_workers),
                    "--max-sessions",
                    str(args.max_sessions),
                    "--max-questions-per-session",
                    str(args.max_questions_per_session),
                ]
            elif args.frame == "supermemory":
                adapter_cmd = [
                    "eval_supermemory.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--max-workers",
                    str(args.max_workers),
                ]
            elif args.frame == "supermemory-local":
                env.setdefault("SUPERMEMORY_API_KEY", "local")
                env.setdefault("SUPERMEMORY_BASE_URL", "http://127.0.0.1:6767")
                adapter_cmd = [
                    "eval_supermemory_local.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--user-num",
                    str(args.limit_users if args.limit_users > 0 else 20),
                    "--max-sessions",
                    str(args.max_sessions),
                    "--max-questions-per-session",
                    str(args.max_questions_per_session),
                    "--max-extracted-memories-per-session",
                    str(args.max_extracted_memories_per_session),
                ]
            else:
                adapter_cmd = [
                    "eval_gemma4_e4b_local.py",
                    "--data-path",
                    str(data_path),
                    "--version",
                    version,
                    "--top-k",
                    str(args.top_k),
                    "--user-num",
                    str(args.limit_users if args.limit_users > 0 else 20),
                    "--max-sessions",
                    str(args.max_sessions),
                    "--max-questions-per-session",
                    str(args.max_questions_per_session),
                    "--max-extracted-memories-per-session",
                    str(args.max_extracted_memories_per_session),
                ]

            run(python_cmd() + adapter_cmd, env=env)
    finally:
        if not args.keep_omlx_running:
            stop_omlx(omlx_process, args.host, args.port)

    if not args.skip_scoring:
        judge_env = os.environ.copy()
        judge_env.update(
            {
                "JUDGE_USE_CODEX_CONFIG": "true",
                "RETRY_TIMES": judge_env.get("RETRY_TIMES", "3"),
                "WAIT_TIME_LOWER": judge_env.get("WAIT_TIME_LOWER", "1"),
                "WAIT_TIME_UPPER": judge_env.get("WAIT_TIME_UPPER", "10"),
                "JUDGE_OPENAI_TIMEOUT": judge_env.get("JUDGE_OPENAI_TIMEOUT", "600"),
            }
        )
        run(
            python_cmd()
            + [
                "evaluation.py",
                "--frame",
                args.frame,
                "--version",
                version,
            ],
            env=judge_env,
        )

        finished_at = datetime.now(timezone.utc).isoformat()
        report_path = write_report(args, version, started_at, finished_at)
        print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
