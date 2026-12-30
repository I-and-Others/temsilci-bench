import hashlib
import json
from pathlib import Path

import pytest

from temsilci_bench.runner import _assert_not_disallowed_model, _verify_manifest
from temsilci_bench.runner import main as runner_main


def test_disallowed_anthropic_claude_model_blocked() -> None:
    with pytest.raises(ValueError):
        _assert_not_disallowed_model("claude-3-7-sonnet", "Judge")
    with pytest.raises(ValueError):
        _assert_not_disallowed_model("anthropic/model", "Target")
    _assert_not_disallowed_model("Qwen/Qwen3-8B", "Judge")


def test_runner_dry_run_dev_pass3_and_reports(tmp_path: Path) -> None:
    rc = runner_main(
        [
            "--suite",
            "suites/v0.1",
            "--split",
            "dev",
            "--dry-run",
            "--dry-run-mode",
            "oracle",
            "--pass-k",
            "3",
            "--output-dir",
            str(tmp_path),
            "--run-name",
            "test_dev_oracle",
        ]
    )
    assert rc == 0
    jpath = tmp_path / "test_dev_oracle.json"
    mpath = tmp_path / "test_dev_oracle.md"
    assert jpath.exists() and mpath.exists()
    data = json.loads(jpath.read_text(encoding="utf-8"))
    assert data["protocol"]["manifest_verified"] is True
    assert data["aggregates"]["overall"]["micro_pass_rate"] == 1.0
    assert data["aggregates"]["overall"]["pass_pow_3"] == 1.0
    assert "routing_decision" in mpath.read_text(encoding="utf-8")


def test_runner_dry_run_retrieval(tmp_path: Path) -> None:
    rc = runner_main(
        [
            "--suite",
            "suites/v0.1",
            "--mode",
            "retrieval",
            "--dry-run",
            "--output-dir",
            str(tmp_path),
            "--run-name",
            "test_ret_dry",
        ]
    )
    assert rc == 0
    data = json.loads((tmp_path / "test_ret_dry.json").read_text(encoding="utf-8"))
    assert data["protocol"]["manifest_verified"] is True
    assert data["retrieval_metrics"]["query_count"] == 48
    assert data["retrieval_metrics"]["recall_at_5"] is not None


def test_verify_manifest_accepts_eol_normalized_but_rejects_content_tamper(tmp_path: Path) -> None:
    content_lf = b'{"id": "1"}\n{"id": "2"}\n'
    content_crlf = content_lf.replace(b"\n", b"\r\n")
    (tmp_path / "data.jsonl").write_bytes(content_lf)
    manifest = {
        "version": "0.1.0",
        "files": [{"path": "data.jsonl", "sha256": hashlib.sha256(content_crlf).hexdigest()}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    _, ok, _ = _verify_manifest(tmp_path)
    assert ok is True

    # Any non-EOL change must still fail verification
    (tmp_path / "data.jsonl").write_bytes(b'{"id": "1"}\n{"id": "3"}\n')
    _, ok_tampered, _ = _verify_manifest(tmp_path)
    assert ok_tampered is False
