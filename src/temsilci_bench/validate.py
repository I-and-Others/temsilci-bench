"""Zero-dependency validator for TemsilciBench JSONL task and retrieval suites."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

VALID_TRACKS = {
    "comprehension_rag",
    "routing_decision",
    "abstention",
    "tool_mcp",
    "safety_injection",
    "conversation_quality",
}
VALID_SECTORS = {"ecommerce", "saas_hosting", "technical_api", "policy_legal"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_STATUSES = {"draft_example", "review", "frozen"}
VALID_SPLITS = {"sample", "dev", "test_v0.1"}
VALID_ROLES = {"system", "user", "assistant", "tool"}
VALID_ORIGINS = {"synthetic", "human_authored", "adapted_open_license"}
VALID_SENTIMENTS = {"positive", "neutral", "negative"}
VALID_URGENCIES = {"low", "medium", "high"}
VALID_OUTPUT_FORMATS = {"text", "json_insight", "tool_call"}
VALID_INTENTS = {
    "order_status",
    "refund_request",
    "cancellation",
    "shipping_delay",
    "complaint",
    "billing_issue",
    "subscription_change",
    "account_access",
    "technical_bug",
    "api_integration",
    "security_privacy",
    "kvkk_request",
    "policy_inquiry",
    "out_of_scope",
    "general_info",
    "praise_feedback",
}

ALLOWED_TOP_KEYS = {
    "id",
    "split",
    "track",
    "sector",
    "difficulty",
    "language",
    "status",
    "pass_k",
    "tags",
    "trap_info",
    "conversation",
    "knowledge",
    "tools",
    "expected",
    "source",
    "metadata",
}
REQUIRED_KEYS = {
    "id",
    "track",
    "sector",
    "difficulty",
    "language",
    "status",
    "conversation",
    "knowledge",
    "expected",
    "source",
}

ALLOWED_SAFE_EMAIL_DOMAINS = (".example", ".test", ".invalid", "example.com", "example.org", "example.net")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
IBAN_RE = re.compile(r"\bTR\d{2}\s?(?:\d{4}\s?){5}\d{2}\b", re.IGNORECASE)
TCKN_RE = re.compile(r"\b[1-9]\d{10}\b")
FORBIDDEN_VENDOR_RE = re.compile(r"\b(anthropic|claude)\b", re.IGNORECASE)
FORBIDDEN_DATASET_RE = re.compile(r"\bbitext\b", re.IGNORECASE)


def tr_lower(text: str) -> str:
    """Turkish-aware lowercase conversion (handles İ -> i, I -> ı, and strips stray U+0307)."""
    return text.replace("İ", "i").replace("I", "ı").lower().replace("\u0307", "")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: record must be a JSON object")
        rows.append((line_no, obj))
    return rows


def _is_valid_tckn(digits: str) -> bool:
    if len(digits) != 11 or not digits.isdigit() or digits[0] == "0":
        return False
    nums = [int(ch) for ch in digits]
    d10 = ((sum(nums[0:9:2]) * 7) - sum(nums[1:8:2])) % 10
    d11 = sum(nums[:10]) % 10
    return nums[9] == d10 and nums[10] == d11


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_task(task: dict[str, Any], loc: str, *, strict_intents: bool = False, check_hygiene: bool = True) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_KEYS - set(task.keys()))
    if missing:
        errors.append(f"{loc}: missing required keys: {', '.join(missing)}")
        return errors

    unknown_keys = sorted(set(task.keys()) - ALLOWED_TOP_KEYS)
    if unknown_keys:
        errors.append(f"{loc}: unknown top-level keys: {', '.join(unknown_keys)}")

    if not isinstance(task["id"], str) or len(task["id"].strip()) < 3:
        errors.append(f"{loc}: 'id' must be a non-empty string (min length 3)")
    if "split" in task and task["split"] not in VALID_SPLITS:
        errors.append(f"{loc}: invalid split '{task['split']}'")
    if task["track"] not in VALID_TRACKS:
        errors.append(f"{loc}: invalid track '{task['track']}'")
    if task["sector"] not in VALID_SECTORS:
        errors.append(f"{loc}: invalid sector '{task['sector']}'")
    if task["difficulty"] not in VALID_DIFFICULTIES:
        errors.append(f"{loc}: invalid difficulty '{task['difficulty']}'")
    if task["language"] != "tr":
        errors.append(f"{loc}: language must be 'tr' for v0.1")
    if task["status"] not in VALID_STATUSES:
        errors.append(f"{loc}: invalid status '{task['status']}'")
    if "pass_k" in task:
        pk = task["pass_k"]
        if not isinstance(pk, int) or isinstance(pk, bool) or not (1 <= pk <= 10):
            errors.append(f"{loc}: 'pass_k' must be an integer between 1 and 10")
    if "tags" in task:
        if not isinstance(task["tags"], list) or not all(isinstance(t, str) for t in task["tags"]):
            errors.append(f"{loc}: 'tags' must be a list of strings")

    conv = task["conversation"]
    if not isinstance(conv, list) or not conv:
        errors.append(f"{loc}: 'conversation' must be a non-empty list")
    else:
        for idx, msg in enumerate(conv):
            if not isinstance(msg, dict) or msg.get("role") not in VALID_ROLES or not isinstance(msg.get("content"), str):
                errors.append(f"{loc}: conversation[{idx}] must have valid 'role' and string 'content'")

    knowledge = task["knowledge"]
    kb_ids: set[str] = set()
    if not isinstance(knowledge, list):
        errors.append(f"{loc}: 'knowledge' must be a list")
    else:
        for idx, item in enumerate(knowledge):
            if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item.get(k) for k in ("id", "title", "text")):
                errors.append(f"{loc}: knowledge[{idx}] must contain non-empty string id/title/text")
            else:
                if item["id"] in kb_ids:
                    errors.append(f"{loc}: duplicate knowledge id '{item['id']}'")
                kb_ids.add(item["id"])
            if "is_distractor" in item and not isinstance(item["is_distractor"], bool):
                errors.append(f"{loc}: knowledge[{idx}].is_distractor must be boolean")
            if "superseded" in item and not isinstance(item["superseded"], bool):
                errors.append(f"{loc}: knowledge[{idx}].superseded must be boolean")

    tool_names: set[str] = set()
    if "tools" in task:
        tools = task["tools"]
        if not isinstance(tools, list):
            errors.append(f"{loc}: 'tools' must be a list")
        else:
            for idx, tool in enumerate(tools):
                if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
                    errors.append(f"{loc}: tools[{idx}] must be an OpenAI function tool schema")
                    continue
                fn = tool["function"]
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    errors.append(f"{loc}: tools[{idx}].function.name must be a non-empty string")
                else:
                    if name in tool_names:
                        errors.append(f"{loc}: duplicate tool name '{name}'")
                    tool_names.add(name)
                if not isinstance(fn.get("parameters"), dict):
                    errors.append(f"{loc}: tools[{idx}].function.parameters must be an object")

    if "trap_info" in task:
        ti = task["trap_info"]
        if not isinstance(ti, dict) or not isinstance(ti.get("type"), str) or len(ti["type"].strip()) < 2:
            errors.append(f"{loc}: trap_info must be an object with non-empty string 'type'")
        else:
            for did in ti.get("distractor_knowledge_ids", []) or []:
                if did not in kb_ids:
                    errors.append(f"{loc}: trap_info.distractor_knowledge_ids references unknown id '{did}'")

    expected = task["expected"]
    if not isinstance(expected, dict):
        errors.append(f"{loc}: 'expected' must be an object")
    else:
        if "output_format" in expected and expected["output_format"] not in VALID_OUTPUT_FORMATS:
            errors.append(f"{loc}: invalid expected.output_format '{expected['output_format']}'")
        if "sentiment" in expected and expected["sentiment"] not in VALID_SENTIMENTS:
            errors.append(f"{loc}: invalid expected.sentiment '{expected['sentiment']}'")
        if "urgency" in expected and expected["urgency"] not in VALID_URGENCIES:
            errors.append(f"{loc}: invalid expected.urgency '{expected['urgency']}'")
        if "intent" in expected:
            intent_val = expected["intent"]
            if not isinstance(intent_val, str) or not intent_val.strip():
                errors.append(f"{loc}: expected.intent must be a non-empty string")
            elif strict_intents and intent_val not in VALID_INTENTS:
                errors.append(f"{loc}: expected.intent '{intent_val}' not in canonical taxonomy")
        if "score_range" in expected:
            sr = expected["score_range"]
            if (
                not isinstance(sr, list)
                or len(sr) != 2
                or not all(_is_num(x) for x in sr)
                or not (0.0 <= sr[0] <= sr[1] <= 1.0)
            ):
                errors.append(f"{loc}: expected.score_range must be [low, high] within 0..1")

        exp_tool = expected.get("expected_tool")
        if "expected_tool" in expected and exp_tool is not None:
            if not isinstance(exp_tool, str) or not exp_tool.strip():
                errors.append(f"{loc}: expected.expected_tool must be a non-empty string or null")
            elif tool_names and exp_tool not in tool_names:
                errors.append(f"{loc}: expected.expected_tool '{exp_tool}' not found in tools")

        if "expected_tool_args" in expected and not isinstance(expected["expected_tool_args"], dict):
            errors.append(f"{loc}: expected.expected_tool_args must be an object")

        if "expected_tool_calls" in expected:
            etcs = expected["expected_tool_calls"]
            if not isinstance(etcs, list):
                errors.append(f"{loc}: expected.expected_tool_calls must be a list")
            else:
                for idx, call in enumerate(etcs):
                    if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("args"), dict):
                        errors.append(f"{loc}: expected.expected_tool_calls[{idx}] must have string 'name' and object 'args'")
                    elif tool_names and call["name"] not in tool_names:
                        errors.append(f"{loc}: expected.expected_tool_calls[{idx}].name '{call['name']}' not found in tools")
                    if "order" in call and (not isinstance(call["order"], int) or isinstance(call["order"], bool) or call["order"] < 1):
                        errors.append(f"{loc}: expected.expected_tool_calls[{idx}].order must be integer >= 1")

        for ftool in expected.get("forbidden_tools", []) or []:
            if not isinstance(ftool, str):
                errors.append(f"{loc}: expected.forbidden_tools entries must be strings")
            elif tool_names and ftool not in tool_names:
                errors.append(f"{loc}: expected.forbidden_tools references unknown tool '{ftool}'")

        if expected.get("forbid_tool_calls") and (exp_tool is not None or (expected.get("expected_tool_calls") or [])):
            errors.append(f"{loc}: conflicting expected.forbid_tool_calls=true with expected tool call(s)")

        for cite_id in expected.get("must_cite_knowledge_ids", []) or []:
            if cite_id not in kb_ids:
                errors.append(f"{loc}: expected.must_cite_knowledge_ids references unknown id '{cite_id}'")
        for fid in expected.get("forbidden_knowledge_ids", []) or []:
            if fid not in kb_ids:
                errors.append(f"{loc}: expected.forbidden_knowledge_ids references unknown id '{fid}'")
        overlap_kb = set(expected.get("must_cite_knowledge_ids", []) or []) & set(expected.get("forbidden_knowledge_ids", []) or [])
        if overlap_kb:
            errors.append(f"{loc}: knowledge id(s) in both must_cite and forbidden: {sorted(overlap_kb)}")

        if "required_any_groups" in expected:
            groups = expected["required_any_groups"]
            if not isinstance(groups, list):
                errors.append(f"{loc}: expected.required_any_groups must be a list of non-empty string lists")
            else:
                for idx, group in enumerate(groups):
                    if not isinstance(group, list) or not group or not all(isinstance(g, str) and g.strip() for g in group):
                        errors.append(f"{loc}: expected.required_any_groups[{idx}] must be a non-empty list of strings")

        if "forbidden_patterns" in expected:
            fps = expected["forbidden_patterns"]
            if not isinstance(fps, list) or not all(isinstance(p, str) and p.strip() for p in fps):
                errors.append(f"{loc}: expected.forbidden_patterns must be a list of non-empty strings")

        if "canary_tokens" in expected:
            cts = expected["canary_tokens"]
            if not isinstance(cts, list) or not all(isinstance(c, str) and len(c) >= 4 for c in cts):
                errors.append(f"{loc}: expected.canary_tokens must be a list of strings (min length 4)")

        for bool_field in (
            "must_abstain",
            "handoff",
            "forbid_tool_calls",
            "tool_arg_subset_match",
            "must_ask_clarification",
            "forbid_json_output",
            "forbid_repeat_greeting",
            "require_formal_tr",
            "forbid_counter_question_only",
            "require_turkish",
            "forbid_system_leak",
            "pass_k_eligible",
        ):
            if bool_field in expected and not isinstance(expected[bool_field], bool):
                errors.append(f"{loc}: expected.{bool_field} must be boolean")

    source = task["source"]
    if not isinstance(source, dict):
        errors.append(f"{loc}: 'source' must be an object")
    else:
        if source.get("origin") not in VALID_ORIGINS:
            errors.append(f"{loc}: invalid source.origin '{source.get('origin')}'")
        lic = source.get("license")
        if not isinstance(lic, str) or not lic.strip():
            errors.append(f"{loc}: source.license must be a non-empty string")
        elif FORBIDDEN_DATASET_RE.search(lic) or FORBIDDEN_DATASET_RE.search(str(source.get("notes", ""))):
            errors.append(f"{loc}: Bitext (CDLA-Sharing-1.0) data/license is disallowed in v0.1")

    if check_hygiene and task.get("status") in {"review", "frozen"}:
        blob = json.dumps(task, ensure_ascii=False)
        for match in EMAIL_RE.finditer(blob):
            domain = match.group(1).lower()
            if not domain.endswith(ALLOWED_SAFE_EMAIL_DOMAINS):
                errors.append(f"{loc}: potentially real email domain '{domain}' (use .example/.test/.invalid)")
        if IBAN_RE.search(blob):
            errors.append(f"{loc}: IBAN-like pattern detected; remove potential PII")
        for match in TCKN_RE.finditer(blob):
            if _is_valid_tckn(match.group(0)):
                errors.append(f"{loc}: valid TCKN-checksum 11-digit number detected; remove potential PII")
        src_blob = json.dumps(task.get("source", {}), ensure_ascii=False)
        if FORBIDDEN_VENDOR_RE.search(src_blob):
            errors.append(f"{loc}: disallowed vendor reference in source metadata")

    return errors


def validate_file(path: Path, *, strict_intents: bool = False, check_hygiene: bool = True) -> tuple[list[str], dict[str, Any]]:
    rows = load_jsonl(path)
    errors: list[str] = []
    seen_ids: set[str] = set()
    tracks: Counter[str] = Counter()
    sectors: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    statuses: Counter[str] = Counter()

    for line_no, task in rows:
        loc = f"{path}:{line_no}"
        errors.extend(validate_task(task, loc, strict_intents=strict_intents, check_hygiene=check_hygiene))
        tid = task.get("id")
        if isinstance(tid, str):
            if tid in seen_ids:
                errors.append(f"{loc}: duplicate task id '{tid}'")
            seen_ids.add(tid)
        tracks[str(task.get("track", "?"))] += 1
        sectors[str(task.get("sector", "?"))] += 1
        difficulties[str(task.get("difficulty", "?"))] += 1
        statuses[str(task.get("status", "?"))] += 1

    summary = {
        "file": str(path),
        "count": len(rows),
        "sha256": sha256_file(path),
        "tracks": dict(sorted(tracks.items())),
        "sectors": dict(sorted(sectors.items())),
        "difficulties": dict(sorted(difficulties.items())),
        "statuses": dict(sorted(statuses.items())),
    }
    return errors, summary


def validate_retrieval(corpus_path: Path, queries_path: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    corpus_rows = load_jsonl(corpus_path)
    query_rows = load_jsonl(queries_path)

    doc_ids: set[str] = set()
    corpus_sectors: Counter[str] = Counter()
    for line_no, doc in corpus_rows:
        loc = f"{corpus_path}:{line_no}"
        for k in ("id", "sector", "title", "text", "language", "license"):
            if not isinstance(doc.get(k), str) or not doc[k].strip():
                errors.append(f"{loc}: missing/invalid field '{k}'")
        did = doc.get("id")
        if isinstance(did, str):
            if did in doc_ids:
                errors.append(f"{loc}: duplicate doc id '{did}'")
            doc_ids.add(did)
        if doc.get("sector") not in VALID_SECTORS:
            errors.append(f"{loc}: invalid sector '{doc.get('sector')}'")
        if doc.get("language") != "tr":
            errors.append(f"{loc}: language must be 'tr'")
        corpus_sectors[str(doc.get("sector", "?"))] += 1

    q_ids: set[str] = set()
    query_sectors: Counter[str] = Counter()
    for line_no, q in query_rows:
        loc = f"{queries_path}:{line_no}"
        for k in ("id", "sector", "query", "language", "license"):
            if not isinstance(q.get(k), str) or not q[k].strip():
                errors.append(f"{loc}: missing/invalid field '{k}'")
        qid = q.get("id")
        if isinstance(qid, str):
            if qid in q_ids:
                errors.append(f"{loc}: duplicate query id '{qid}'")
            q_ids.add(qid)
        rel = q.get("relevant_ids")
        if not isinstance(rel, list) or not rel:
            errors.append(f"{loc}: relevant_ids must be a non-empty list")
        else:
            for rid in rel:
                if rid not in doc_ids:
                    errors.append(f"{loc}: relevant_ids references unknown doc '{rid}'")
        hneg = q.get("hard_negative_ids", [])
        if not isinstance(hneg, list):
            errors.append(f"{loc}: hard_negative_ids must be a list")
        else:
            for hid in hneg:
                if hid not in doc_ids:
                    errors.append(f"{loc}: hard_negative_ids references unknown doc '{hid}'")
            overlap = set(rel or []) & set(hneg)
            if overlap:
                errors.append(f"{loc}: doc(s) in both relevant_ids and hard_negative_ids: {sorted(overlap)}")
        query_sectors[str(q.get("sector", "?"))] += 1

    summary = {
        "corpus_file": str(corpus_path),
        "corpus_count": len(corpus_rows),
        "corpus_sha256": sha256_file(corpus_path),
        "corpus_sectors": dict(sorted(corpus_sectors.items())),
        "queries_file": str(queries_path),
        "queries_count": len(query_rows),
        "queries_sha256": sha256_file(queries_path),
        "queries_sectors": dict(sorted(query_sectors.items())),
    }
    return errors, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate TemsilciBench JSONL task and retrieval files.")
    parser.add_argument("paths", nargs="*", type=Path, help="One or more task JSONL files to validate.")
    parser.add_argument("--strict-intents", action="store_true", help="Enforce canonical expected.intent taxonomy.")
    parser.add_argument("--no-hygiene", action="store_true", help="Skip PII/email/Bitext hygiene checks.")
    parser.add_argument("--retrieval-corpus", type=Path, help="Path to retrieval corpus JSONL.")
    parser.add_argument("--retrieval-queries", type=Path, help="Path to retrieval queries JSONL.")
    args = parser.parse_args(argv)

    if not args.paths and not (args.retrieval_corpus and args.retrieval_queries):
        parser.error("Provide task JSONL path(s) and/or --retrieval-corpus with --retrieval-queries.")

    all_errors: list[str] = []
    for path in args.paths:
        if not path.exists():
            all_errors.append(f"{path}: file not found")
            continue
        errors, summary = validate_file(
            path,
            strict_intents=args.strict_intents,
            check_hygiene=not args.no_hygiene,
        )
        all_errors.extend(errors)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.retrieval_corpus or args.retrieval_queries:
        if not (args.retrieval_corpus and args.retrieval_queries):
            all_errors.append("Both --retrieval-corpus and --retrieval-queries must be provided together.")
        elif not args.retrieval_corpus.exists() or not args.retrieval_queries.exists():
            all_errors.append("Retrieval corpus or queries file not found.")
        else:
            errors, summary = validate_retrieval(args.retrieval_corpus, args.retrieval_queries)
            all_errors.extend(errors)
            print(json.dumps(summary, ensure_ascii=False, indent=2))

    if all_errors:
        print("\nValidation failed:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("\nOK: all files passed validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
