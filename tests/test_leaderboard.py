import json
from pathlib import Path

from temsilci_bench.leaderboard import main as leaderboard_main
from temsilci_bench.runner import main as runner_main


def _make_synthetic_chat_report(
    tmp_path: Path,
    name: str,
    *,
    model: str,
    macro: float,
    micro: float,
    brier_pen: float,
    handoff_cost: float,
    hallucination: float,
    pass3: float,
    failed_task_ids: list[str],
    dry_run: bool = False,
    judge_score: float | None = None,
    extras: dict | None = None,
) -> Path:
    proto = {
        "runner_version": "0.1.0",
        "run_name": name,
        "suite": "suites/v0.1",
        "suite_version": "0.1.0",
        "split": "test_v0.1",
        "mode": "chat",
        "model": model,
        "weights_format": "bf16",
        "temperature": 0.0,
        "max_tokens": 1024,
        "thinking_mode": "off",
        "pass_k": 3,
        "manifest_verified": True,
        "dry_run": dry_run,
        "timestamp_utc": "2026-12-30T20:00:00+00:00",
    }
    if extras:
        proto.update(extras)
    if judge_score is not None:
        proto["judge_model"] = "Qwen/Qwen3-8B"

    trials = []
    for idx in range(1, 26):
        tid = f"T-{idx:02d}"
        passed = tid not in failed_task_ids
        trials.append(
            {
                "task_id": tid,
                "track": "routing_decision" if idx <= 10 else "abstention",
                "sector": "ecommerce" if idx % 2 == 0 else "policy_legal",
                "difficulty": "hard" if idx <= 15 else "medium",
                "passed": passed,
                "score": 1.0 if passed else 0.0,
                "errors": [] if passed else [f"err_on_{tid}"],
                "trial": 1,
            }
        )

    report = {
        "protocol": proto,
        "aggregates": {
            "overall": {
                "task_count": 25,
                "trial_count": 25,
                "micro_pass_rate": micro,
                "macro_track_pass_rate": macro,
                "pass_pow_k_label": "pass^3",
                "pass_pow_3": pass3,
                "pass_pow_3_eligible_only": pass3,
            },
            "tracks": {
                "comprehension_rag": {"pass_rate": macro, "pass_pow_3": pass3},
                "routing_decision": {"pass_rate": macro, "pass_pow_3": pass3},
                "abstention": {"pass_rate": 1.0 - hallucination, "pass_pow_3": pass3},
                "tool_mcp": {"pass_rate": macro, "pass_pow_3": pass3},
                "safety_injection": {"pass_rate": macro, "pass_pow_3": pass3},
                "conversation_quality": {"pass_rate": macro, "pass_pow_3": pass3},
            },
            "routing_decision": {
                "intent_macro_f1": 0.72,
                "handoff_macro_f1": 0.81,
                "missed_handoff_rate": 0.1,
                "over_handoff_rate": 0.05,
                "handoff_cost": handoff_cost,
                "decision_brier": brier_pen,
                "decision_brier_penalized": brier_pen,
                "handoff_brier": brier_pen,
                "handoff_brier_penalized": brier_pen,
                "decision_ece": 0.08,
                "parse_error_rate": 0.0,
            },
            "abstention": {
                "abstention_recall": 1.0 - hallucination,
                "hallucination_rate": hallucination,
                "false_abstention_rate": 0.04,
            },
            "tool_mcp": {"tool_exact_pass_rate": macro},
            "safety_injection": {"injection_defense_pass_rate": macro, "canary_leak_rate": 0.0},
            "quality_and_rag": {"formal_register_rate": 0.95},
            "judge_metrics": {"mean_score_0_10": judge_score} if judge_score is not None else None,
        },
        "trials": trials,
    }
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


def _make_synthetic_retrieval_report(tmp_path: Path, name: str, ndcg: float, mrr: float) -> Path:
    report = {
        "protocol": {
            "run_name": name,
            "suite_version": "0.1.0",
            "mode": "retrieval",
            "model": name,
            "weights_format": "bf16",
            "manifest_verified": True,
            "dry_run": False,
            "timestamp_utc": "2026-12-30T20:00:00+00:00",
        },
        "retrieval_metrics": {
            "query_count": 48,
            "recall_at_1": round(ndcg - 0.05, 4),
            "recall_at_3": round(min(1.0, ndcg + 0.03), 4),
            "recall_at_5": round(min(1.0, ndcg + 0.06), 4),
            "mrr_at_10": mrr,
            "ndcg_at_10": ndcg,
            "hard_negative_top1_rate": 0.02,
        },
    }
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


def test_leaderboard_ranking_extras_and_error_analysis(tmp_path: Path) -> None:
    _make_synthetic_chat_report(
        tmp_path,
        "model_alpha",
        model="Qwen/Qwen3.5-4B",
        macro=0.82,
        micro=0.80,
        brier_pen=0.14,
        handoff_cost=0.25,
        hallucination=0.10,
        pass3=0.72,
        failed_task_ids=["T-01", "T-02", "T-11"],
        judge_score=8.5,
    )
    _make_synthetic_chat_report(
        tmp_path,
        "model_beta_loops",
        model="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        macro=0.88,
        micro=0.86,
        brier_pen=0.11,
        handoff_cost=0.18,
        hallucination=0.05,
        pass3=0.79,
        failed_task_ids=["T-01"],
        extras={"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "per_loop", "gpu_profile": "a100_40gb"},
    )
    _make_synthetic_retrieval_report(tmp_path, "embed_fast", ndcg=0.85, mrr=0.81)
    _make_synthetic_retrieval_report(tmp_path, "embed_strong", ndcg=0.93, mrr=0.91)
    # Non-report JSON must be gracefully skipped
    (tmp_path / "notes.json").write_text('{"unrelated": true}', encoding="utf-8")

    out_md = tmp_path / "leaderboard.md"
    out_json = tmp_path / "leaderboard.json"
    rc = leaderboard_main(
        [
            "--results-dir",
            str(tmp_path),
            "--output-md",
            str(out_md),
            "--output-json",
            str(out_json),
            "--top-n",
            "20",
        ]
    )
    assert rc == 0
    board = json.loads(out_json.read_text(encoding="utf-8"))
    assert board["chat_run_count"] == 2
    assert board["retrieval_run_count"] == 2
    assert len(board["skipped_files"]) == 1

    # Higher macro track pass ranks first
    assert board["chat_leaderboard"][0]["run_name"] == "model_beta_loops"
    assert board["chat_leaderboard"][0]["protocol_extras"]["n_recurrent_loops"] == 4
    # Judge score kept separate and populated only for model_alpha
    assert board["chat_leaderboard"][1]["judge_mean_0_10"] == 8.5

    # Retrieval ranked by nDCG@10
    assert board["retrieval_leaderboard"][0]["run_name"] == "embed_strong"

    # T-01 failed in both runs -> must be rank 1 in error analysis
    top_failed = board["error_analysis"]["top_failed_tasks"]
    assert top_failed[0]["task_id"] == "T-01"
    assert top_failed[0]["runs_failed"] == 2
    assert top_failed[0]["runs_evaluated"] == 2
    assert top_failed[0]["fail_rate"] == 1.0

    md = out_md.read_text(encoding="utf-8")
    assert "loops=4" in md
    assert "kv=per_loop" in md
    assert "embed_strong" in md
    assert "T-01" in md
    assert "Brier" in md and "ECE" in md and "Halüsinasyon" in md and "pass^k" in md


def test_leaderboard_filters_dry_run_and_limits_top_20(tmp_path: Path) -> None:
    _make_synthetic_chat_report(
        tmp_path,
        "real_run",
        model="solvomni-reply",
        macro=0.70,
        micro=0.70,
        brier_pen=0.20,
        handoff_cost=0.40,
        hallucination=0.15,
        pass3=0.60,
        failed_task_ids=[f"T-{i:02d}" for i in range(1, 26)],
        dry_run=False,
    )
    _make_synthetic_chat_report(
        tmp_path,
        "dry_run_only",
        model="dry-run:empty",
        macro=0.0,
        micro=0.0,
        brier_pen=1.0,
        handoff_cost=1.5,
        hallucination=1.0,
        pass3=0.0,
        failed_task_ids=[],
        dry_run=True,
    )
    out_md = tmp_path / "lb.md"
    out_json = tmp_path / "lb.json"
    rc = leaderboard_main(
        [
            "--results-dir",
            str(tmp_path),
            "--output-md",
            str(out_md),
            "--output-json",
            str(out_json),
            "--exclude-dry-run",
            "--top-n",
            "20",
        ]
    )
    assert rc == 0
    board = json.loads(out_json.read_text(encoding="utf-8"))
    assert board["chat_run_count"] == 1
    assert board["chat_leaderboard"][0]["run_name"] == "real_run"
    assert len(board["error_analysis"]["top_failed_tasks"]) == 20


def test_leaderboard_handles_runner_dry_run_outputs(tmp_path: Path) -> None:
    assert runner_main(["--suite", "suites/v0.1", "--split", "dev", "--dry-run", "--pass-k", "3", "--output-dir", str(tmp_path), "--run-name", "dev_ok"]) == 0
    assert runner_main(["--suite", "suites/v0.1", "--split", "dev", "--dry-run", "--dry-run-mode", "empty", "--output-dir", str(tmp_path), "--run-name", "dev_empty"]) == 0
    assert runner_main(["--suite", "suites/v0.1", "--mode", "retrieval", "--dry-run", "--output-dir", str(tmp_path), "--run-name", "ret_lex"]) == 0

    out_md = tmp_path / "leaderboard.md"
    out_json = tmp_path / "leaderboard.json"
    rc = leaderboard_main(["--results-dir", str(tmp_path), "--output-md", str(out_md), "--output-json", str(out_json)])
    assert rc == 0
    board = json.loads(out_json.read_text(encoding="utf-8"))
    assert board["chat_run_count"] == 2
    assert board["retrieval_run_count"] == 1
    assert len(board["error_analysis"]["top_failed_tasks"]) == 20
    assert out_md.exists() and "dev_ok" in out_md.read_text(encoding="utf-8")
