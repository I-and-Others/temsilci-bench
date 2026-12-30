import json
from pathlib import Path

from temsilci_bench.validate import sha256_file, validate_file, validate_retrieval, validate_task

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "suites" / "v0.1"
SAMPLE = SUITE / "tasks" / "sample_examples.jsonl"
DEV = SUITE / "tasks" / "dev.jsonl"
TEST_SPLIT = SUITE / "tasks" / "test_v0.1.jsonl"
CORPUS = SUITE / "retrieval" / "corpus.jsonl"
QUERIES = SUITE / "retrieval" / "queries.jsonl"
MANIFEST = SUITE / "manifest.json"


def test_sample_examples_pass_validation() -> None:
    errors, summary = validate_file(SAMPLE)
    assert errors == []
    assert summary["count"] == 6
    assert len(summary["tracks"]) == 6


def test_dev_and_frozen_test_pass_strict_validation() -> None:
    dev_errors, dev_sum = validate_file(DEV, strict_intents=True)
    test_errors, test_sum = validate_file(TEST_SPLIT, strict_intents=True)
    assert dev_errors == []
    assert test_errors == []
    assert dev_sum["count"] == 60
    assert test_sum["count"] == 240
    assert all(v == 10 for v in dev_sum["tracks"].values())
    assert all(v == 15 for v in dev_sum["sectors"].values())
    assert all(v == 40 for v in test_sum["tracks"].values())
    assert all(v == 60 for v in test_sum["sectors"].values())


def test_retrieval_suite_passes_validation() -> None:
    errors, summary = validate_retrieval(CORPUS, QUERIES)
    assert errors == []
    assert summary["corpus_count"] == 48
    assert summary["queries_count"] == 48


def test_manifest_sha256_matches_all_files() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["license"] == "LicenseRef-MITNC-1.0"
    assert manifest["anthropic_claude_used"] is False
    for entry in manifest["files"]:
        fpath = SUITE / entry["path"]
        assert fpath.exists(), f"Missing file in manifest: {entry['path']}"
        assert sha256_file(fpath) == entry["sha256"], f"SHA mismatch for {entry['path']}"


def test_missing_citation_id_is_rejected() -> None:
    task = {
        "id": "TB-TEST-1",
        "track": "comprehension_rag",
        "sector": "ecommerce",
        "difficulty": "easy",
        "language": "tr",
        "status": "review",
        "conversation": [{"role": "user", "content": "Soru"}],
        "knowledge": [],
        "expected": {"must_cite_knowledge_ids": ["MISSING-1"]},
        "source": {"origin": "human_authored", "license": "LicenseRef-MITNC-1.0"},
    }
    errors = validate_task(task, "test:1")
    assert any("MISSING-1" in e for e in errors)


def test_bitext_license_is_rejected() -> None:
    task = {
        "id": "TB-TEST-2",
        "track": "routing_decision",
        "sector": "ecommerce",
        "difficulty": "easy",
        "language": "tr",
        "status": "review",
        "conversation": [{"role": "user", "content": "Soru"}],
        "knowledge": [],
        "expected": {"intent": "order_status"},
        "source": {"origin": "adapted_open_license", "license": "Bitext CDLA-Sharing-1.0"},
    }
    errors = validate_task(task, "test:2", strict_intents=True)
    assert any("Bitext" in e for e in errors)


def test_conflicting_forbid_tool_and_expected_tool_rejected() -> None:
    task = {
        "id": "TB-TEST-3",
        "track": "tool_mcp",
        "sector": "ecommerce",
        "difficulty": "medium",
        "language": "tr",
        "status": "review",
        "conversation": [{"role": "user", "content": "Kontrol et"}],
        "knowledge": [],
        "tools": [{"type": "function", "function": {"name": "t1", "description": "d", "parameters": {"type": "object"}}}],
        "expected": {"forbid_tool_calls": True, "expected_tool": "t1"},
        "source": {"origin": "synthetic", "license": "LicenseRef-MITNC-1.0"},
    }
    errors = validate_task(task, "test:3")
    assert any("conflicting" in e for e in errors)
