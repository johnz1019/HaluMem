import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval_arika import assemble_results

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "arika_artifact_one_user.jsonl")


def _fake_llm(prompt: str) -> str:
    return "Columbus"


def test_retrieval_only_frame_injects_system_response():
    users = assemble_results(FIXTURE, mode="retrieval", llm=_fake_llm)
    qa = users[0]["sessions"][0]["questions"][0]
    assert qa["system_response"] == "Columbus"
    assert "context" in qa
    assert users[0]["sessions"][0]["extracted_memories"]


def test_e2e_frame_uses_arika_answer():
    users = assemble_results(FIXTURE, mode="e2e", llm=None)
    qa = users[0]["sessions"][0]["questions"][0]
    assert qa["system_response"] == "Columbus"


def test_no_memories_from_system_so_no_update_records():
    users = assemble_results(FIXTURE, mode="retrieval", llm=_fake_llm)
    mp = users[0]["sessions"][0]["memory_points"]
    assert all("memories_from_system" not in m for m in mp)


def test_preserves_scorer_required_qa_fields_and_copies_timing():
    users = assemble_results(FIXTURE, mode="retrieval", llm=_fake_llm)
    qa = users[0]["sessions"][0]["questions"][0]
    assert qa["answer"] == "Columbus"
    assert qa["evidence"][0]["memory_content"] == "User lives in Columbus"
    assert qa["search_duration_ms"] == 1.0
