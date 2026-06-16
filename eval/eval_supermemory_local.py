import argparse
import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Iterable

from supermemory import Supermemory
from tqdm import tqdm

from llms import llm_request
from prompts import PROMPT_MEMOS


TEMPLATE_SUPERMEMORY_LOCAL = """Memories for user {user_id}:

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


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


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


def make_client() -> Supermemory:
    return Supermemory(
        api_key=os.getenv("SUPERMEMORY_API_KEY", "local"),
        base_url=os.getenv("SUPERMEMORY_BASE_URL", "http://127.0.0.1:6767"),
    )


def extract_facts_with_gemma(dialogue: list[dict], max_facts: int) -> list[str]:
    if max_facts <= 0:
        return []

    conversation = "\n".join(
        f"{turn.get('role', '')}: {' '.join(str(turn.get('content', '')).split())}"
        for turn in dialogue
        if turn.get("role") != "system" and str(turn.get("content", "")).strip()
    )
    prompt = f"""{CUSTOM_FACT_EXTRACTION_PROMPT}

Extract at most {max_facts} facts.

Conversation:
{conversation}
"""
    try:
        data = parse_json_object(llm_request(prompt))
        facts = data.get("facts", [])
    except Exception as exc:
        print(f"[supermemory-local] fact extraction failed: {exc}")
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


def wait_for_document(client: Supermemory, document_id: str) -> tuple[str, float]:
    start = time.time()
    timeout_s = float(os.getenv("SUPERMEMORY_LOCAL_INDEX_TIMEOUT", "12"))
    poll_s = float(os.getenv("SUPERMEMORY_LOCAL_INDEX_POLL", "2"))
    stop_statuses = set(
        item.strip()
        for item in os.getenv("SUPERMEMORY_LOCAL_INDEX_READY_STATUSES", "embedding,indexing,done,failed").split(",")
        if item.strip()
    )
    status = "unknown"

    while time.time() - start < timeout_s:
        response = client.memories.get(document_id)
        status = response.model_dump().get("status") or getattr(response, "status", "unknown")
        if status in stop_statuses:
            break
        time.sleep(poll_s)

    return status, (time.time() - start) * 1000


def add_memory(
    client: Supermemory,
    user_id: str,
    dialogue: list[dict],
    conv_id: str,
    max_facts: int,
) -> tuple[list[dict], float]:
    start = time.time()
    facts = extract_facts_with_gemma(dialogue, max_facts)
    if not facts:
        return [], (time.time() - start) * 1000

    response = client.memories.add(
        content="\n".join(f"- {fact}" for fact in facts),
        container_tag=user_id,
        metadata={
            "conv_id": conv_id,
            "fact_count": len(facts),
            "source": "gemma4_e4b_extracted_facts",
        },
    )
    status, index_duration_ms = wait_for_document(client, response.id)
    documents = [
        {
            "id": response.id,
            "memory": fact,
            "status": status,
            "index_duration_ms": index_duration_ms,
        }
        for fact in facts
    ]

    return documents, (time.time() - start) * 1000


def search_memory(
    client: Supermemory,
    query: str,
    user_id: str,
    top_k: int = 20,
) -> tuple[str, list[str], float]:
    start = time.time()
    response = client.search.documents(
        q=query,
        container_tags=[user_id],
        limit=top_k,
        rerank=env_bool("SUPERMEMORY_LOCAL_RERANK", False),
        rewrite_query=env_bool("SUPERMEMORY_LOCAL_REWRITE_QUERY", False),
        chunk_threshold=float(os.getenv("SUPERMEMORY_LOCAL_CHUNK_THRESHOLD", "0")),
        document_threshold=float(os.getenv("SUPERMEMORY_LOCAL_DOCUMENT_THRESHOLD", "0")),
        include_full_docs=True,
        only_matching_chunks=env_bool("SUPERMEMORY_LOCAL_ONLY_MATCHING_CHUNKS", False),
    )

    memories = []
    seen = set()
    for item in response.model_dump().get("results", []):
        text = item.get("content") or ""
        if not text:
            chunks = item.get("chunks") or []
            text = "\n".join(chunk.get("content", "") for chunk in chunks if chunk.get("content"))
        text = " ".join(str(text).split())
        if not text or text in seen:
            continue
        seen.add(text)
        timestamp = item.get("updated_at") or item.get("updatedAt") or item.get("created_at") or item.get("createdAt") or ""
        memories.append(f"{timestamp}: {text}" if timestamp else text)

    context = TEMPLATE_SUPERMEMORY_LOCAL.format(
        user_id=user_id,
        memories=json.dumps(memories, indent=4, ensure_ascii=False),
    )
    return context, memories, (time.time() - start) * 1000


def process_user(
    client: Supermemory,
    user_data: dict,
    *,
    top_k: int,
    version: str,
    max_sessions: int,
    max_questions_per_session: int,
    max_extracted_memories_per_session: int,
) -> dict:
    user_name = f"{extract_user_name(user_data['persona_info'])}_{version}".replace(" ", "_")
    sessions = user_data["sessions"]
    if max_sessions > 0:
        sessions = sessions[:max_sessions]

    new_user_data = {
        "uuid": user_data["uuid"],
        "user_name": user_name,
        "sessions": [],
    }

    for session_id, session in enumerate(tqdm(sessions, total=len(sessions), desc=f"Processing user {user_name}"), 1):
        new_session = {
            "memory_points": copy.deepcopy(session["memory_points"]),
            "dialogue": session["dialogue"],
        }

        dialogue = [
            {
                "role": turn["role"],
                "content": turn["content"],
                "timestamp": turn.get("timestamp", ""),
            }
            for turn in session["dialogue"]
        ]
        documents, duration_ms = add_memory(
            client,
            user_name,
            dialogue,
            conv_id=f"{session_id}_{user_name}",
            max_facts=max_extracted_memories_per_session,
        )
        new_session["response_id_ls"] = [item["id"] for item in documents]
        new_session["supermemory_document_statuses"] = [item["status"] for item in documents]
        new_session["add_dialogue_duration_ms"] = duration_ms

        if session.get("is_generated_qa_session", False):
            new_session["is_generated_qa_session"] = True
            del new_session["dialogue"]
            del new_session["memory_points"]
            new_user_data["sessions"].append(new_session)
            continue

        new_session["extracted_memories"] = [item["memory"] for item in documents]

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
            prompt = PROMPT_MEMOS.format(context=context, question=qa["question"])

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
    frame = "supermemory-local"
    save_path = Path("results") / f"{frame}-{version}"
    save_path.mkdir(parents=True, exist_ok=True)
    output_file = save_path / f"{frame}_eval_results.jsonl"
    tmp_dir = save_path / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if output_file.exists():
        output_file.unlink()

    client = make_client()

    processed = 0
    for user_data in iter_jsonl(data_path):
        processed += 1
        result = process_user(
            client,
            user_data,
            top_k=top_k,
            version=version,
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
