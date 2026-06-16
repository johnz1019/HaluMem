import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_gemma4_e4b_omlx_eval import (
    DEFAULT_BASE,
    DEFAULT_MODEL,
    DEFAULT_OMLX,
    EVAL_DIR,
    FRAMES,
    load_env_file,
    preflight_frame,
)


DEFAULT_VERSION_PREFIX = "gemma4-e4b-medium-user1"
LOCAL_FRAMES = ["memzero-local", "memos", "memobase", "supermemory-local"]


def python_cmd() -> list[str]:
    from shutil import which

    uv = which("uv")
    if uv:
        return [uv, "run", "python"]
    return [sys.executable]


def result_path(frame: str, version: str) -> Path:
    return EVAL_DIR / "results" / f"{frame}-{version}" / f"{frame}_eval_stat_result.json"


def run_frame(args: argparse.Namespace, frame: str, version: str) -> dict:
    existing = result_path(frame, version)
    if existing.exists() and not args.force:
        return {
            "frame": frame,
            "version": version,
            "status": "existing",
            "result_path": str(existing),
        }

    try:
        preflight_frame(frame, os.environ.copy())
    except Exception as exc:
        return {
            "frame": frame,
            "version": version,
            "status": "skipped",
            "reason": str(exc),
        }

    cmd = python_cmd() + [
        "run_gemma4_e4b_omlx_eval.py",
        "--frame",
        frame,
        "--data-path",
        str(args.data_path),
        "--version",
        version,
        "--limit-users",
        str(args.limit_users),
        "--max-workers",
        str(args.max_workers),
        "--top-k",
        str(args.top_k),
        "--max-sessions",
        str(args.max_sessions),
        "--max-questions-per-session",
        str(args.max_questions_per_session),
        "--max-extracted-memories-per-session",
        str(args.max_extracted_memories_per_session),
        "--omlx-bin",
        str(args.omlx_bin),
        "--model-path",
        str(args.model_path),
        "--base-dir",
        str(args.base_dir),
        "--port",
        str(args.port),
    ]

    completed = subprocess.run(cmd, cwd=EVAL_DIR, check=False)
    if completed.returncode != 0:
        return {
            "frame": frame,
            "version": version,
            "status": "failed",
            "returncode": completed.returncode,
        }
    return {
        "frame": frame,
        "version": version,
        "status": "completed",
        "result_path": str(result_path(frame, version)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/HaluMem-Medium.jsonl"))
    parser.add_argument("--version-prefix", default=DEFAULT_VERSION_PREFIX)
    parser.add_argument("--frames", nargs="+", default=LOCAL_FRAMES)
    parser.add_argument("--limit-users", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--max-questions-per-session", type=int, default=0)
    parser.add_argument("--max-extracted-memories-per-session", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--omlx-bin", type=Path, default=DEFAULT_OMLX)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--port", type=int, default=50634)
    args = parser.parse_args()

    load_env_file(EVAL_DIR / ".env")
    load_env_file(EVAL_DIR.parent / ".env")
    load_env_file(EVAL_DIR.parent / ".env copy")

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(args.data_path),
        "version_prefix": args.version_prefix,
        "frames": [],
    }

    for frame in args.frames:
        version = f"{args.version_prefix}-{frame}"
        if frame == "gemma4-e4b" and args.version_prefix == DEFAULT_VERSION_PREFIX:
            version = "gemma4-e4b-medium-user1-fullsessions"
        manifest["frames"].append(run_frame(args, frame, version))

    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    report_dir = EVAL_DIR / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = report_dir / f"{args.version_prefix}-matrix-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Matrix manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
