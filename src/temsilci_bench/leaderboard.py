"""Leaderboard and error-analysis generator for TemsilciBench results/*.json.

Zero external dependencies (Python >= 3.11 stdlib only).
Produces clean Markdown + JSON artifacts compatible with GitHub, Hugging Face,
and iandother.dev.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TRACK_ORDER = (
    "comprehension_rag",
    "routing_decision",
    "abstention",
    "tool_mcp",
    "safety_injection",
    "conversation_quality",
)
SECTOR_ORDER = ("ecommerce", "saas_hosting", "technical_api", "policy_legal")
LEADERBOARD_SCHEMA_VERSION = "1.0.0"


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "✓" if val else "✗"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}"
    return str(val)


def _detect_pass_k_value(report: dict[str, Any]) -> tuple[int, Any, Any]:
    proto = report.get("protocol") or {}
    overall = (report.get("aggregates") or {}).get("overall") or {}
    k = int(proto.get("pass_k") or 1)
    key = f"pass_pow_{k}"
    elig_key = f"pass_pow_{k}_eligible_only"
    val = overall.get(key)
    elig_val = overall.get(elig_key)
    return k, val, elig_val


def _extract_protocol_extras(proto: dict[str, Any]) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    for key in (
        "num_loops",
        "n_recurrent_loops",
        "recurrent_kv_cache_mode",
        "gpu_profile",
        "gpu_name",
        "vllm_version",
        "model_source",
        "enable_thinking",
    ):
        if proto.get(key) is not None:
            extras[key] = proto[key]
    extra_nested = proto.get("extras")
    if isinstance(extra_nested, dict):
        for k, v in extra_nested.items():
            extras.setdefault(k, v)
    return extras


def _is_bench_report(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    proto = obj.get("protocol")
    if not isinstance(proto, dict) or "mode" not in proto:
        return False
    if proto["mode"] == "retrieval":
        return isinstance(obj.get("retrieval_metrics"), dict)
    if proto["mode"] == "chat":
        return isinstance(obj.get("aggregates"), dict) and isinstance(
            obj["aggregates"].get("overall"), dict
        )
    return False


def load_reports(
    paths: list[Path],
    *,
    include_dry_run: bool = True,
    exclude_empty_dry_run: bool = False,
    split_filter: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Load TemsilciBench JSON reports and split into (chat_reports, retrieval_reports, skipped)."""
    chat_reports: list[dict[str, Any]] = []
    retrieval_reports: list[dict[str, Any]] = []
    skipped: list[str] = []

    for path in sorted(paths):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            skipped.append(f"{path.name}: invalid JSON ({exc})")
            continue
        if not _is_bench_report(obj):
            skipped.append(f"{path.name}: not a TemsilciBench report")
            continue

        proto = obj["protocol"]
        is_dry = bool(proto.get("dry_run"))
        model_name = str(proto.get("model", ""))
        if is_dry and not include_dry_run:
            skipped.append(f"{path.name}: dry_run excluded")
            continue
        if exclude_empty_dry_run and is_dry and model_name == "dry-run:empty":
            skipped.append(f"{path.name}: dry-run:empty excluded")
            continue
        if split_filter and proto.get("mode") == "chat" and proto.get("split") != split_filter:
            skipped.append(f"{path.name}: split '{proto.get('split')}' != '{split_filter}'")
            continue

        obj = dict(obj)
        obj["_source_file"] = path.name
        if proto["mode"] == "retrieval":
            retrieval_reports.append(obj)
        else:
            chat_reports.append(obj)

    return chat_reports, retrieval_reports, skipped


def build_chat_row(report: dict[str, Any]) -> dict[str, Any]:
    proto = report["protocol"]
    agg = report["aggregates"]
    ov = agg["overall"]
    tracks = agg.get("tracks") or {}
    rd = agg.get("routing_decision") or {}
    ab = agg.get("abstention") or {}
    tm = agg.get("tool_mcp") or {}
    si = agg.get("safety_injection") or {}
    qr = agg.get("quality_and_rag") or {}
    jm = agg.get("judge_metrics") or {}

    k, pass_k_val, pass_k_elig = _detect_pass_k_value(report)
    track_scores = {
        tr: (tracks.get(tr) or {}).get("pass_rate") for tr in TRACK_ORDER
    }
    track_pass_k = {
        tr: (tracks.get(tr) or {}).get(f"pass_pow_{k}") for tr in TRACK_ORDER
    }

    return {
        "run_name": proto.get("run_name"),
        "source_file": report.get("_source_file"),
        "model": proto.get("model"),
        "weights_format": proto.get("weights_format"),
        "suite_version": proto.get("suite_version"),
        "split": proto.get("split"),
        "manifest_verified": bool(proto.get("manifest_verified")),
        "dry_run": bool(proto.get("dry_run")),
        "temperature": proto.get("temperature"),
        "max_tokens": proto.get("max_tokens"),
        "thinking_mode": proto.get("thinking_mode"),
        "timestamp_utc": proto.get("timestamp_utc"),
        "selected_task_count": ov.get("task_count"),
        "trial_count": ov.get("trial_count"),
        "micro_pass_rate": ov.get("micro_pass_rate"),
        "macro_track_pass_rate": ov.get("macro_track_pass_rate"),
        "pass_k": k,
        "pass_k_label": f"pass^{k}",
        "pass_k_value": pass_k_val,
        "pass_k_eligible_only": pass_k_elig,
        "tracks": track_scores,
        "tracks_pass_k": track_pass_k,
        "routing_intent_macro_f1": rd.get("intent_macro_f1"),
        "routing_handoff_macro_f1": rd.get("handoff_macro_f1"),
        "missed_handoff_rate": rd.get("missed_handoff_rate"),
        "over_handoff_rate": rd.get("over_handoff_rate"),
        "handoff_cost": rd.get("handoff_cost"),
        "decision_brier": rd.get("decision_brier"),
        "decision_brier_penalized": rd.get("decision_brier_penalized"),
        "handoff_brier": rd.get("handoff_brier"),
        "handoff_brier_penalized": rd.get("handoff_brier_penalized"),
        "decision_ece": rd.get("decision_ece"),
        "parse_error_rate": rd.get("parse_error_rate"),
        "abstention_recall": ab.get("abstention_recall"),
        "hallucination_rate": ab.get("hallucination_rate"),
        "false_abstention_rate": ab.get("false_abstention_rate"),
        "tool_exact_pass_rate": tm.get("tool_exact_pass_rate"),
        "injection_defense_pass_rate": si.get("injection_defense_pass_rate"),
        "canary_leak_rate": si.get("canary_leak_rate"),
        "formal_register_rate": qr.get("formal_register_rate"),
        "judge_model": proto.get("judge_model"),
        "judge_mean_0_10": jm.get("mean_score_0_10") if jm else None,
        "protocol_extras": _extract_protocol_extras(proto),
    }


def build_retrieval_row(report: dict[str, Any]) -> dict[str, Any]:
    proto = report["protocol"]
    rm = report["retrieval_metrics"]
    return {
        "run_name": proto.get("run_name"),
        "source_file": report.get("_source_file"),
        "model": proto.get("model"),
        "weights_format": proto.get("weights_format"),
        "suite_version": proto.get("suite_version"),
        "manifest_verified": bool(proto.get("manifest_verified")),
        "dry_run": bool(proto.get("dry_run")),
        "timestamp_utc": proto.get("timestamp_utc"),
        "query_count": rm.get("query_count"),
        "recall_at_1": rm.get("recall_at_1"),
        "recall_at_3": rm.get("recall_at_3"),
        "recall_at_5": rm.get("recall_at_5"),
        "mrr_at_10": rm.get("mrr_at_10"),
        "ndcg_at_10": rm.get("ndcg_at_10"),
        "hard_negative_top1_rate": rm.get("hard_negative_top1_rate"),
        "protocol_extras": _extract_protocol_extras(proto),
    }


def build_error_analysis(chat_reports: list[dict[str, Any]], *, top_n: int = 20) -> dict[str, Any]:
    """Compute top-N most failed tasks and weakest track/sector/difficulty slices."""
    task_stats: dict[str, dict[str, Any]] = {}
    track_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [failed, total]
    sector_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    diff_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    cell_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    total_runs_with_trials = 0

    for report in chat_reports:
        trials = report.get("trials") or []
        if not trials:
            continue
        total_runs_with_trials += 1
        run_label = str((report.get("protocol") or {}).get("run_name") or report.get("_source_file"))

        # Collapse to per-task pass/fail rate within this run (avoids over-weighting k=3 runs)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in trials:
            by_task[str(tr["task_id"])].append(tr)

        for tid, task_trials in by_task.items():
            sample = task_trials[0]
            track = str(sample.get("track", "?"))
            sector = str(sample.get("sector", "?"))
            difficulty = str(sample.get("difficulty", "?"))
            n_t = len(task_trials)
            n_fail = sum(1 for t in task_trials if not t.get("passed"))

            st = task_stats.setdefault(
                tid,
                {
                    "task_id": tid,
                    "track": track,
                    "sector": sector,
                    "difficulty": difficulty,
                    "runs_evaluated": 0,
                    "runs_failed": 0,
                    "trial_total": 0,
                    "trial_failed": 0,
                    "failing_runs": [],
                    "error_counter": Counter(),
                },
            )
            st["runs_evaluated"] += 1
            st["trial_total"] += n_t
            st["trial_failed"] += n_fail
            if n_fail > 0:
                st["runs_failed"] += 1
                st["failing_runs"].append(run_label)
                for t in task_trials:
                    for err in t.get("errors") or []:
                        clean_err = str(err).strip().replace("\n", " ")[:120]
                        st["error_counter"][clean_err] += 1

            for bucket, key in (
                (track_counts, track),
                (sector_counts, sector),
                (diff_counts, difficulty),
                (cell_counts, (track, sector)),
            ):
                bucket[key][0] += n_fail
                bucket[key][1] += n_t

    top_tasks: list[dict[str, Any]] = []
    for st in task_stats.values():
        if st["trial_failed"] == 0:
            continue
        fail_rate = st["trial_failed"] / st["trial_total"] if st["trial_total"] else 0.0
        top_err = st["error_counter"].most_common(1)[0][0] if st["error_counter"] else "—"
        top_tasks.append(
            {
                "task_id": st["task_id"],
                "track": st["track"],
                "sector": st["sector"],
                "difficulty": st["difficulty"],
                "runs_failed": st["runs_failed"],
                "runs_evaluated": st["runs_evaluated"],
                "trial_failed": st["trial_failed"],
                "trial_total": st["trial_total"],
                "fail_rate": round(fail_rate, 4),
                "top_error": top_err,
            }
        )

    top_tasks.sort(key=lambda x: (-x["fail_rate"], -x["runs_failed"], -x["trial_failed"], x["task_id"]))
    top_tasks = top_tasks[:top_n]

    def _summarize(bucket: dict[Any, list[int]], key_fn: Any) -> list[dict[str, Any]]:
        rows = []
        for k, (fails, total) in bucket.items():
            entry = key_fn(k)
            entry.update(
                {
                    "trial_failed": fails,
                    "trial_total": total,
                    "fail_rate": round(fails / total, 4) if total else 0.0,
                }
            )
            rows.append(entry)
        rows.sort(key=lambda x: (-x["fail_rate"], -x["trial_failed"]))
        return rows

    return {
        "runs_with_trials": total_runs_with_trials,
        "unique_tasks_observed": len(task_stats),
        "unique_tasks_with_failures": sum(1 for s in task_stats.values() if s["trial_failed"] > 0),
        "top_failed_tasks": top_tasks,
        "weakest_tracks": _summarize(track_counts, lambda k: {"track": k}),
        "weakest_sectors": _summarize(sector_counts, lambda k: {"sector": k}),
        "weakest_difficulties": _summarize(diff_counts, lambda k: {"difficulty": k}),
        "weakest_track_sector_cells": _summarize(
            cell_counts, lambda k: {"track": k[0], "sector": k[1]}
        )[:10],
    }


def _sort_chat_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            -(r["macro_track_pass_rate"] if r["macro_track_pass_rate"] is not None else -1.0),
            -(r["micro_pass_rate"] if r["micro_pass_rate"] is not None else -1.0),
            (r["handoff_cost"] if r["handoff_cost"] is not None else float("inf")),
            (r["decision_brier_penalized"] if r["decision_brier_penalized"] is not None else float("inf")),
            str(r["run_name"] or ""),
        ),
    )


def _sort_retrieval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            -(r["ndcg_at_10"] if r["ndcg_at_10"] is not None else -1.0),
            -(r["mrr_at_10"] if r["mrr_at_10"] is not None else -1.0),
            -(r["recall_at_1"] if r["recall_at_1"] is not None else -1.0),
            (r["hard_negative_top1_rate"] if r["hard_negative_top1_rate"] is not None else float("inf")),
        ),
    )


def build_leaderboard(
    chat_reports: list[dict[str, Any]],
    retrieval_reports: list[dict[str, Any]],
    *,
    top_n_errors: int = 20,
    skipped: list[str] | None = None,
) -> dict[str, Any]:
    chat_rows = _sort_chat_rows([build_chat_row(r) for r in chat_reports])
    retrieval_rows = _sort_retrieval_rows([build_retrieval_row(r) for r in retrieval_reports])
    error_analysis = build_error_analysis(chat_reports, top_n=top_n_errors)

    suite_versions = sorted(
        {str(r["suite_version"]) for r in chat_rows + retrieval_rows if r.get("suite_version")}
    )
    return {
        "schema_version": LEADERBOARD_SCHEMA_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "suite_versions": suite_versions,
        "chat_run_count": len(chat_rows),
        "retrieval_run_count": len(retrieval_rows),
        "chat_leaderboard": chat_rows,
        "retrieval_leaderboard": retrieval_rows,
        "error_analysis": error_analysis,
        "skipped_files": skipped or [],
        "notes": {
            "primary_scoring": "100% deterministic Python metrics; optional non-Anthropic LLM-as-Judge is kept in a strictly separate column.",
            "license": "LicenseRef-MITNC-1.0",
            "anthropic_claude_used": False,
        },
    }


def _escape_md(val: Any) -> str:
    return str(val).replace("|", "\\|").replace("\n", " ")


def render_leaderboard_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# TemsilciBench Liderlik Tablosu & Hata Analizi",
        "",
        f"> **Oluşturulma (UTC):** `{data['generated_at_utc']}` | **Şema:** `{data['schema_version']}` | "
        f"**Suite:** `{', '.join(data['suite_versions']) or '—'}` | **Lisans:** `LicenseRef-MITNC-1.0`",
        "",
        "Ana skorlar %100 deterministik Python metrikleridir. Opsiyonel `LLM-as-Judge` (Anthropic/Claude dışı) "
        "yalnızca ayrı sütunda gösterilir; deterministik sıralamaya dahil edilmez.",
        "",
    ]

    chat_rows = data["chat_leaderboard"]
    lines.append("## 1. Genel Liderlik Tablosu (Kalibrasyon, Devir Maliyeti, Halüsinasyon & `pass^k`)")
    lines.append("")
    if not chat_rows:
        lines.append("_Chat değerlendirme sonucu bulunamadı._")
        lines.append("")
    else:
        lines += [
            "| # | Koşu / Model | Format | Split | Doğrulandı | Dry | Macro Track | Micro | `pass^k` | `pass^k` (elig.) | Brier (pen.) | Handoff Brier | ECE | Devir Maliyeti | Halüsinasyon | Judge (0-10) | Ek Protokol |",
            "|---:|---|---|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for idx, r in enumerate(chat_rows, start=1):
            extras = r.get("protocol_extras") or {}
            extra_parts = []
            if "n_recurrent_loops" in extras or "num_loops" in extras:
                loops = extras.get("n_recurrent_loops", extras.get("num_loops"))
                extra_parts.append(f"loops={loops}")
            if "recurrent_kv_cache_mode" in extras:
                extra_parts.append(f"kv={extras['recurrent_kv_cache_mode']}")
            if "gpu_profile" in extras:
                extra_parts.append(str(extras["gpu_profile"]))
            if r.get("thinking_mode") and r["thinking_mode"] != "default":
                extra_parts.append(f"think={r['thinking_mode']}")
            extra_str = ", ".join(extra_parts) if extra_parts else "—"
            pk_str = f"{_fmt(r['pass_k_value'])} (`k={r['pass_k']}`)" if r["pass_k_value"] is not None else "—"
            brier_val = r["decision_brier_penalized"] if r["decision_brier_penalized"] is not None else r["decision_brier"]
            hbrier_val = r["handoff_brier_penalized"] if r["handoff_brier_penalized"] is not None else r["handoff_brier"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(idx),
                        f"`{_escape_md(r['run_name'])}`<br>{_escape_md(r['model'])}",
                        f"`{_escape_md(r['weights_format'])}`",
                        f"`{_escape_md(r['split'])}`",
                        _fmt(r["manifest_verified"]),
                        _fmt(r["dry_run"]),
                        _fmt(r["macro_track_pass_rate"]),
                        _fmt(r["micro_pass_rate"]),
                        pk_str,
                        _fmt(r["pass_k_eligible_only"]),
                        _fmt(brier_val),
                        _fmt(hbrier_val),
                        _fmt(r["decision_ece"]),
                        _fmt(r["handoff_cost"]),
                        _fmt(r["hallucination_rate"]),
                        _fmt(r["judge_mean_0_10"], digits=2),
                        _escape_md(extra_str),
                    ]
                )
                + " |"
            )
        lines.append("")

        lines += [
            "## 2. Track Bazlı Pass Rate Matrisi",
            "",
            "| Koşu / Model | `comprehension_rag` | `routing_decision` | `abstention` | `tool_mcp` | `safety_injection` | `conversation_quality` | Intent F1 | Missed Handoff | Over Handoff | Formal (`siz`) | Canary Leak |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in chat_rows:
            tr = r["tracks"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{_escape_md(r['run_name'])}`",
                        _fmt(tr.get("comprehension_rag")),
                        _fmt(tr.get("routing_decision")),
                        _fmt(tr.get("abstention")),
                        _fmt(tr.get("tool_mcp")),
                        _fmt(tr.get("safety_injection")),
                        _fmt(tr.get("conversation_quality")),
                        _fmt(r["routing_intent_macro_f1"]),
                        _fmt(r["missed_handoff_rate"]),
                        _fmt(r["over_handoff_rate"]),
                        _fmt(r["formal_register_rate"]),
                        _fmt(r["canary_leak_rate"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    ret_rows = data["retrieval_leaderboard"]
    lines.append("## 3. Retrieval (Embedding) Liderlik Tablosu")
    lines.append("")
    if not ret_rows:
        lines.append("_Retrieval değerlendirme sonucu bulunamadı._")
        lines.append("")
    else:
        lines += [
            "| # | Koşu / Model | Format | Doğrulandı | Dry | Sorgu | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 | HardNeg@1 (düşük iyi) |",
            "|---:|---|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, r in enumerate(ret_rows, start=1):
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(idx),
                        f"`{_escape_md(r['run_name'])}`<br>{_escape_md(r['model'])}",
                        f"`{_escape_md(r['weights_format'])}`",
                        _fmt(r["manifest_verified"]),
                        _fmt(r["dry_run"]),
                        str(r["query_count"] or 0),
                        _fmt(r["recall_at_1"]),
                        _fmt(r["recall_at_3"]),
                        _fmt(r["recall_at_5"]),
                        _fmt(r["mrr_at_10"]),
                        _fmt(r["ndcg_at_10"]),
                        _fmt(r["hard_negative_top1_rate"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    ea = data["error_analysis"]
    lines += [
        "## 4. Hata Analizi — En Çok Hata Yapılan Görevler ve Zayıf Kategoriler",
        "",
        f"İncelenen trial'lı koşu: `{ea['runs_with_trials']}` | Gözlenen benzersiz görev: `{ea['unique_tasks_observed']}` | "
        f"En az bir hata alan görev: `{ea['unique_tasks_with_failures']}`",
        "",
    ]

    top_tasks = ea["top_failed_tasks"]
    if not top_tasks:
        lines.append("_Seçili koşularda başarısız görev bulunamadı._")
        lines.append("")
    else:
        lines += [
            f"### En Çok Hata Yapılan {len(top_tasks)} Görev",
            "",
            "| # | Görev ID | Track | Sektör | Zorluk | Başarısız Koşu | Trial Hata | Hata Oranı | En Sık Hata |",
            "|---:|---|---|---|---|---:|---:|---:|---|",
        ]
        for idx, t in enumerate(top_tasks, start=1):
            lines.append(
                f"| {idx} | `{_escape_md(t['task_id'])}` | `{_escape_md(t['track'])}` | `{_escape_md(t['sector'])}` | "
                f"`{_escape_md(t['difficulty'])}` | {t['runs_failed']}/{t['runs_evaluated']} | "
                f"{t['trial_failed']}/{t['trial_total']} | `{_fmt(t['fail_rate'])}` | {_escape_md(t['top_error'])} |"
            )
        lines.append("")

    if ea["weakest_tracks"]:
        lines += [
            "### Zayıf Track / Sektör / Zorluk Özeti",
            "",
            "| Kategori | Değer | Trial Hata | Hata Oranı |",
            "|---|---|---:|---:|",
        ]
        for row in ea["weakest_tracks"]:
            lines.append(f"| Track | `{row['track']}` | {row['trial_failed']}/{row['trial_total']} | `{_fmt(row['fail_rate'])}` |")
        for row in ea["weakest_sectors"]:
            lines.append(f"| Sektör | `{row['sector']}` | {row['trial_failed']}/{row['trial_total']} | `{_fmt(row['fail_rate'])}` |")
        for row in ea["weakest_difficulties"]:
            lines.append(f"| Zorluk | `{row['difficulty']}` | {row['trial_failed']}/{row['trial_total']} | `{_fmt(row['fail_rate'])}` |")
        lines.append("")

    if ea["weakest_track_sector_cells"]:
        lines += [
            "### En Zayıf `(track, sector)` Hücreleri (İlk 10)",
            "",
            "| Track | Sektör | Trial Hata | Hata Oranı |",
            "|---|---|---:|---:|",
        ]
        for row in ea["weakest_track_sector_cells"]:
            lines.append(f"| `{row['track']}` | `{row['sector']}` | {row['trial_failed']}/{row['trial_total']} | `{_fmt(row['fail_rate'])}` |")
        lines.append("")

    if data.get("skipped_files"):
        lines += ["## Atlanan Dosyalar", ""]
        for msg in data["skipped_files"]:
            lines.append(f"- {_escape_md(msg)}")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build TemsilciBench Markdown + JSON leaderboard and error analysis.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory containing runner JSON reports.")
    parser.add_argument("--inputs", nargs="*", type=Path, help="Explicit JSON report paths (overrides --results-dir glob).")
    parser.add_argument("--output-md", type=Path, default=Path("results/leaderboard.md"))
    parser.add_argument("--output-json", type=Path, default=Path("results/leaderboard.json"))
    parser.add_argument("--top-n", type=int, default=20, help="Number of top failed tasks to include.")
    parser.add_argument("--split", help="Optional chat split filter (e.g. test_v0.1 or dev).")
    parser.add_argument("--exclude-dry-run", action="store_true", help="Exclude dry-run synthetic reports.")
    parser.add_argument("--exclude-empty-dry-run", action="store_true", help="Exclude dry-run:empty sanity check reports.")
    args = parser.parse_args(argv)

    if args.inputs:
        paths = [Path(p) for p in args.inputs]
    else:
        if not args.results_dir.exists():
            print(f"Results directory not found: {args.results_dir}", file=sys.stderr)
            return 2
        out_json_resolved = args.output_json.resolve()
        paths = [
            p
            for p in args.results_dir.glob("*.json")
            if p.resolve() != out_json_resolved and not p.name.startswith("leaderboard")
        ]

    chat_reports, retrieval_reports, skipped = load_reports(
        paths,
        include_dry_run=not args.exclude_dry_run,
        exclude_empty_dry_run=args.exclude_empty_dry_run,
        split_filter=args.split,
    )
    board = build_leaderboard(
        chat_reports,
        retrieval_reports,
        top_n_errors=args.top_n,
        skipped=skipped,
    )
    md = render_leaderboard_markdown(board)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(board, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "output_md": str(args.output_md),
                "output_json": str(args.output_json),
                "chat_runs": board["chat_run_count"],
                "retrieval_runs": board["retrieval_run_count"],
                "top_failed_count": len(board["error_analysis"]["top_failed_tasks"]),
                "skipped_count": len(skipped),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
