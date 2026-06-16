import argparse
import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Iterable

from mem0 import Memory
from tqdm import tqdm

from local_mem0_components import HashLangchainEmbeddings
from llms import llm_request
from prompts import PROMPT_MEMZERO


TEMPLATE_MEM0_LOCAL = """Memories for user {user_id}:

    {memories}
"""

CUSTOM_FACT_EXTRACTION_PROMPT = """
You extract durable personal memories from dialogue for a long-term memory system.

Rules:
- Extract facts only from user messages.
- Keep personal details, preferences, goals, plans, relationships, health/work/life events, and explicit updates.
- Preserve names, dates, places, quantities, and emotional context when present.
- Do not invent facts.
- Return JSON only with this shape: {"facts": ["fact 1", "fact 2"]}.
"""

CUSTOM_UPDATE_MEMORY_PROMPT = """
You update a user's long-term memories.

Given old memories and newly extracted facts, decide whether each new fact should ADD a new memory, UPDATE an old one, DELETE an obsolete one, or do nothing.

Return JSON only:
{
  "memory": [
    {"event": "ADD", "text": "new memory"},
    {"event": "UPDATE", "id": "old memory id", "old_memory": "old memory", "text": "updated memory"},
    {"event": "DELETE", "id": "old memory id", "text": "memory to delete"},
    {"event": "NONE", "text": "fact already covered"}
  ]
}
"""


def parse_json_object(content: str) -> dict:
    match = re.search(r"```json\s*(\{.*?\})\s*```", content, re.DOTALL)
    if not match:
        match = re.search(r"```\s*(\{.*?\})\s*```", content, re.DOTALL)
    if match:
        return json.loads(match.group(1).strip())

    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        return json.loads(content[start:end + 1])
    raise ValueError(f"No JSON object found in model output: {content[:500]}")


def iter_jsonl(file_path: Path) -> Iterable[dict]:
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_user_name(persona_info: str) -> str:
    match = re.search(r"Name:\s*(.*?); Gender:", persona_info)
    if not match:
        raise ValueError("No name found.")
    return match.group(1).strip()


def make_local_mem0(version: str) -> Memory:
    base_path = Path(os.getenv("MEM0_LOCAL_DIR", "runs/mem0-local")) / version
    base_path.mkdir(parents=True, exist_ok=True)

    return Memory.from_config(
        {
            "version": "v1.1",
            "history_db_path": str(base_path / "history.db"),
            "llm": {
                "provider": "openai",
                "config": {
                    "model": os.environ["OPENAI_MODEL"],
                    "api_key": os.environ.get("OPENAI_API_KEY", "local-omlx"),
                    "openai_base_url": os.environ["OPENAI_BASE_URL"],
                    "temperature": float(os.getenv("MEM0_LOCAL_LLM_TEMPERATURE", "0")),
                    "max_tokens": int(os.getenv("MEM0_LOCAL_LLM_MAX_TOKENS", "2048")),
                },
            },
            "embedder": {
                "provider": "langchain",
                "config": {
                    "model": HashLangchainEmbeddings(
                        embedding_dims=int(os.getenv("MEM0_LOCAL_EMBEDDING_DIMS", "384")),
                    ),
                    "embedding_dims": int(os.getenv("MEM0_LOCAL_EMBEDDING_DIMS", "384")),
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": f"halumem_{version}".replace("-", "_"),
                    "embedding_model_dims": int(os.getenv("MEM0_LOCAL_EMBEDDING_DIMS", "384")),
                    "path": str(base_path / "qdrant"),
                    "on_disk": True,
                },
            },
            "custom_fact_extraction_prompt": CUSTOM_FACT_EXTRACTION_PROMPT,
            "custom_update_memory_prompt": CUSTOM_UPDATE_MEMORY_PROMPT,
        }
    )


def extract_facts_with_gemma(message: list[dict], max_facts: int) -> list[str]:
    if max_facts <= 0:
        return []

    dialogue = "\n".join(
        f"{turn.get('role', '')}: {' '.join(str(turn.get('content', '')).split())}"
        for turn in message
        if turn.get("role") != "system" and str(turn.get("content", "")).strip()
    )
    prompt = f"""{CUSTOM_FACT_EXTRACTION_PROMPT}

Extract at most {max_facts} facts.

Conversation:
{dialogue}
"""
    try:
        data = parse_json_object(llm_request(prompt))
        facts = data.get("facts", [])
    except Exception as exc:
        print(f"[memzero-local] fact extraction failed: {exc}")
        return []

    normalized = []
    seen = set()
    for fact in facts:
        item = " ".join(str(fact).split()).strip(" -")
        if not item or item in seen:
            continue
        seen.add(item)
        normalized.append(item)
        if len(normalized) >= max_facts:
            break
    return normalized


def add_memory(client: Memory, user_id: str, message: list[dict], max_facts: int) -> tuple[dict, float]:
    start = time.time()
    facts = extract_facts_with_gemma(message, max_facts)
    if facts:
        result = client.add(
            [{"role": "user", "content": fact} for fact in facts],
            user_id=user_id,
            infer=False,
        )
    else:
        result = {"results": []}
    return result, (time.time() - start) * 1000


def search_memory(client: Memory, query: str, user_id: str, top_k: int = 20) -> tuple[str, list[str], float]:
    start = time.time()
    results = client.search(query=query, limit=top_k, user_id=user_id)
    memories = []
    for memory in results.get("results", []):
        timestamp = memory.get("updated_at") or memory.get("created_at") or ""
        memories.append(f"{timestamp}: {memory.get('memory', '')}")

    context = TEMPLATE_MEM0_LOCAL.format(
        user_id=user_id,
        memories=json.dumps(memories, indent=4),
    )
    return context, memories, (time.time() - start) * 1000


def process_user(
    client: Memory,
    user_data: dict,
    *,
    top_k: int,
    max_sessions: int,
    max_questions_per_session: int,
    max_extracted_memories_per_session: int,
) -> dict:
    user_name = extract_user_name(user_data["persona_info"])
    sessions = user_data["sessions"]
    if max_sessions > 0:
        sessions = sessions[:max_sessions]

    try:
        client.delete_all(user_id=user_name)
    except Exception:
        pass

    new_user_data = {
        "uuid": user_data["uuid"],
        "user_name": user_name,
        "sessions": [],
    }

    for session in tqdm(sessions, total=len(sessions), desc=f"Processing user {user_name}"):
        new_session = {
            "memory_points": copy.deepcopy(session["memory_points"]),
            "dialogue": session["dialogue"],
        }

        formatted_dialogue = [
            {
                "role": turn["role"],
                "content": turn["content"],
            }
            for turn in session["dialogue"]
        ]

        result, duration_ms = add_memory(
            client,
            user_name,
            formatted_dialogue,
            max_facts=max_extracted_memories_per_session,
        )
        new_session["add_dialogue_duration_ms"] = duration_ms

        if session.get("is_generated_qa_session", False):
            new_session["is_generated_qa_session"] = True
            del new_session["dialogue"]
            del new_session["memory_points"]
            new_user_data["sessions"].append(new_session)
            continue

        new_session["extracted_memories"] = [
            item["memory"]
            for item in result.get("results", [])
            if item.get("memory")
        ]

        for memory in new_session["memory_points"]:
            if memory["is_update"] == "False" or not memory["original_memories"]:
                continue
            _, memories_from_system, duration_ms = search_memory(
                client,
                memory["memory_content"],
                user_name,
                top_k=10,
            )
            memory["memories_from_system"] = memories_from_system
            memory["search_duration_ms"] = duration_ms

        if "questions" not in session:
            new_user_data["sessions"].append(new_session)
            continue

        questions = session["questions"]
        if max_questions_per_session > 0:
            questions = questions[:max_questions_per_session]

        new_session["questions"] = []
        for qa in questions:
            context, _, duration_ms = search_memory(client, qa["question"], user_name, top_k=top_k)

            prompt = PROMPT_MEMZERO.format(
                context=context,
                question=qa["question"],
            )

            start_response = time.time()
            response = llm_request(prompt)

            new_qa = copy.deepcopy(qa)
            new_qa["context"] = context
            new_qa["search_duration_ms"] = duration_ms
            new_qa["system_response"] = response
            new_qa["response_duration_ms"] = (time.time() - start_response) * 1000
            new_session["questions"].append(new_qa)

        new_user_data["sessions"].append(new_session)

    return new_user_data


def main(
    *,
    data_path: Path,
    version: str,
    top_k: int,
    user_num: int,
    max_sessions: int,
    max_questions_per_session: int,
    max_extracted_memories_per_session: int,
) -> Path:
    frame = "memzero-local"
    save_path = Path("results") / f"{frame}-{version}"
    save_path.mkdir(parents=True, exist_ok=True)
    output_file = save_path / f"{frame}_eval_results.jsonl"
    tmp_dir = save_path / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if output_file.exists():
        output_file.unlink()

    client = make_local_mem0(version)
    try:
        client.reset()
    except Exception:
        pass

    processed = 0
    for user_data in iter_jsonl(data_path):
        processed += 1
        result = process_user(
            client,
            user_data,
            top_k=top_k,
            max_sessions=max_sessions,
            max_questions_per_session=max_questions_per_session,
            max_extracted_memories_per_session=max_extracted_memories_per_session,
        )

        tmp_file = tmp_dir / f"{user_data['uuid']}.json"
        tmp_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        with output_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"[{processed}/{user_num}] Saved {tmp_file}")

        if processed >= user_num:
            break

    print(f"Final results saved to: {output_file}")
    return output_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--user-num", type=int, default=1)
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--max-questions-per-session", type=int, default=0)
    parser.add_argument("--max-extracted-memories-per-session", type=int, default=6)
    args = parser.parse_args()

    main(
        data_path=args.data_path,
        version=args.version,
        top_k=args.top_k,
        user_num=args.user_num,
        max_sessions=args.max_sessions,
        max_questions_per_session=args.max_questions_per_session,
        max_extracted_memories_per_session=args.max_extracted_memories_per_session,
    )
    os._exit(0)
