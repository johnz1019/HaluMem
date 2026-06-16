import argparse
import json
import os

from prompts import PROMPT_MEMZERO


def _iter_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _default_llm(prompt: str) -> str:
    from llms import llm_request

    return llm_request(prompt)


def assemble_results(artifact_path: str, mode: str, llm=_default_llm):
    users = []
    for user in _iter_jsonl(artifact_path):
        for session in user["sessions"]:
            arika_qs = session.get("arika_questions", []) or []
            for index, qa in enumerate(session.get("questions", []) or []):
                arika = arika_qs[index] if index < len(arika_qs) else {}
                qa["context"] = arika.get("context", "")
                if "search_duration_ms" in arika:
                    qa["search_duration_ms"] = arika["search_duration_ms"]
                if "answer_duration_ms" in arika:
                    qa["response_duration_ms"] = arika["answer_duration_ms"]
                if mode == "e2e":
                    qa["system_response"] = arika.get("arika_answer", "")
                else:
                    prompt = PROMPT_MEMZERO.format(context=qa["context"], question=qa["question"])
                    qa["system_response"] = llm(prompt)
            session.pop("arika_questions", None)
        users.append(user)
    return users


def main(artifact_path: str, frame: str, version: str, mode: str):
    save_dir = f"results/{frame}-{version}/"
    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, f"{frame}_eval_results.jsonl")
    users = assemble_results(artifact_path, mode=mode)
    with open(out, "w", encoding="utf-8") as f:
        for user in users:
            f.write(json.dumps(user, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--frame", default="arika", choices=["arika", "arika-e2e", "arika-points"])
    parser.add_argument("--version", default="smoke")
    parser.add_argument("--mode", default="retrieval", choices=["retrieval", "e2e"])
    args = parser.parse_args()
    main(args.artifact, args.frame, args.version, args.mode)
