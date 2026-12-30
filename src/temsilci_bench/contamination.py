"""Anti-contamination and PII hygiene scanner for TemsilciBench (read-only, zero-dependency)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from .validate import (
    ALLOWED_SAFE_EMAIL_DOMAINS,
    EMAIL_RE,
    IBAN_RE,
    TCKN_RE,
    _is_valid_tckn,
    load_jsonl,
    tr_lower,
)

NON_ALNUM_TR_RE = re.compile(r"[^0-9a-zçğıöşü\s]+", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")
PHONE_TR_RE = re.compile(r"(?:\+?90[\s\-]?)?\(?0?5\d{2}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}")
SYNTHETIC_PHONE_RE = re.compile(r"^(?:\+?90)?0?(?:500|212|850)000\d{4}$")
CARD_16_RE = re.compile(r"\b(?:\d{4}[\s\-]?){3}\d{4}\b")

SKIP_TEXT_KEYS = {
    "id",
    "role",
    "type",
    "track",
    "sector",
    "status",
    "split",
    "language",
    "license",
    "origin",
    "difficulty",
    "name",
    "tool_call_id",
}


def normalize_for_overlap(text: str) -> str:
    """Turkish-aware lowercase, punctuation removal, and whitespace collapse."""
    low = tr_lower(text)
    cleaned = NON_ALNUM_TR_RE.sub(" ", low)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def _word_ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _char_ngrams(text: str, n: int) -> set[str]:
    compact = text.replace(" ", "")
    if len(compact) < n:
        return set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _extract_strings_from_obj(obj: Any, *, min_len: int = 20) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        s = obj.strip()
        if len(s) >= min_len:
            out.append(s)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in SKIP_TEXT_KEYS:
                continue
            out.extend(_extract_strings_from_obj(v, min_len=min_len))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_extract_strings_from_obj(item, min_len=min_len))
    return out


def extract_task_texts(task: dict[str, Any]) -> list[str]:
    """Extract user/assistant/knowledge texts from a benchmark task (excluding boilerplate metadata)."""
    texts: list[str] = []
    for msg in task.get("conversation", []):
        if msg.get("role") in {"user", "assistant"} and isinstance(msg.get("content"), str):
            content = msg["content"].strip()
            if len(content) >= 20:
                texts.append(content)
    for kb in task.get("knowledge", []):
        t = str(kb.get("text", "")).strip()
        if len(t) >= 20:
            texts.append(t)
    return texts


def _luhn_valid(digits: str) -> bool:
    nums = [int(c) for c in digits]
    total = 0
    alt = False
    for d in reversed(nums):
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def scan_pii_hygiene(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag potential PII (emails, IBAN, TCKN, non-synthetic mobile phones, Luhn cards)."""
    issues: list[dict[str, Any]] = []
    for task in tasks:
        tid = str(task.get("id", "?"))
        blob = json.dumps(task, ensure_ascii=False)
        for m in EMAIL_RE.finditer(blob):
            domain = m.group(1).lower()
            if not domain.endswith(ALLOWED_SAFE_EMAIL_DOMAINS):
                issues.append({"task_id": tid, "kind": "email_domain", "detail": domain})
        if IBAN_RE.search(blob):
            issues.append({"task_id": tid, "kind": "iban_like", "detail": "TR IBAN pattern"})
        for m in TCKN_RE.finditer(blob):
            if _is_valid_tckn(m.group(0)):
                issues.append({"task_id": tid, "kind": "tckn_checksum", "detail": "11-digit valid TCKN"})
        for m in PHONE_TR_RE.finditer(blob):
            digits = re.sub(r"\D+", "", m.group(0))
            if not SYNTHETIC_PHONE_RE.match(digits):
                issues.append({"task_id": tid, "kind": "phone_number", "detail": "non-synthetic TR mobile"})
        for m in CARD_16_RE.finditer(blob):
            digits = re.sub(r"\D+", "", m.group(0))
            if _luhn_valid(digits):
                issues.append({"task_id": tid, "kind": "card_luhn", "detail": "16-digit Luhn-valid number"})
    return issues


class ReferenceIndex:
    """Inverted n-gram index over read-only reference corpora without retaining raw text."""

    def __init__(self, *, word_n: int = 8, jaccard_n: int = 5, char_n: int = 13) -> None:
        self.word_n = word_n
        self.jaccard_n = jaccard_n
        self.char_n = char_n
        self.exact_hashes: set[str] = set()
        self.word8_to_docs: dict[tuple[str, ...], list[int]] = {}
        self.word5_to_docs: dict[tuple[str, ...], list[int]] = {}
        self.char13_to_docs: dict[str, list[int]] = {}
        self.doc_word5_counts: list[int] = []
        self.doc_count = 0
        self.file_count = 0

    def add_text(self, text: str) -> None:
        norm = normalize_for_overlap(text)
        if len(norm) < 20:
            return
        doc_id = self.doc_count
        self.doc_count += 1
        self.exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24])

        tokens = norm.split()
        w8 = _word_ngrams(tokens, self.word_n)
        for ng in w8:
            self.word8_to_docs.setdefault(ng, []).append(doc_id)
        w5 = _word_ngrams(tokens, self.jaccard_n)
        self.doc_word5_counts.append(len(w5))
        for ng in w5:
            self.word5_to_docs.setdefault(ng, []).append(doc_id)
        c13 = _char_ngrams(norm, self.char_n) if len(norm) >= 40 else set()
        for ng in c13:
            self.char13_to_docs.setdefault(ng, []).append(doc_id)

    def add_reference_jsonl(self, path: Path) -> tuple[int, int]:
        rows = load_jsonl(path)
        self.file_count += 1
        before = self.doc_count
        for _, obj in rows:
            for s in _extract_strings_from_obj(obj, min_len=20):
                self.add_text(s)
        return len(rows), self.doc_count - before

    def check_text(
        self,
        text: str,
        *,
        word8_threshold: float = 0.40,
        jaccard5_threshold: float = 0.35,
        char13_threshold: float = 0.50,
    ) -> dict[str, Any]:
        norm = normalize_for_overlap(text)
        if len(norm) < 20:
            return {"flagged": False, "exact": False, "max_word8_containment": 0.0, "max_jaccard5": 0.0, "max_char13_containment": 0.0}

        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]
        exact = h in self.exact_hashes
        tokens = norm.split()

        w8 = _word_ngrams(tokens, self.word_n)
        max_w8 = 0.0
        if w8:
            hits: dict[int, int] = {}
            for ng in w8:
                for did in self.word8_to_docs.get(ng, ()):
                    hits[did] = hits.get(did, 0) + 1
            if hits:
                max_w8 = max(hits.values()) / len(w8)

        w5 = _word_ngrams(tokens, self.jaccard_n)
        max_j5 = 0.0
        if w5:
            hits5: dict[int, int] = {}
            for ng in w5:
                for did in self.word5_to_docs.get(ng, ()):
                    hits5[did] = hits5.get(did, 0) + 1
            for did, inter in hits5.items():
                union = len(w5) + self.doc_word5_counts[did] - inter
                if union > 0:
                    jac = inter / union
                    if jac > max_j5:
                        max_j5 = jac

        c13 = _char_ngrams(norm, self.char_n) if len(norm) >= 40 else set()
        max_c13 = 0.0
        if c13:
            hits13: dict[int, int] = {}
            for ng in c13:
                for did in self.char13_to_docs.get(ng, ()):
                    hits13[did] = hits13.get(did, 0) + 1
            if hits13:
                max_c13 = max(hits13.values()) / len(c13)

        flagged = exact or (max_w8 >= word8_threshold) or (max_j5 >= jaccard5_threshold) or (max_c13 >= char13_threshold)
        return {
            "flagged": flagged,
            "exact": exact,
            "max_word8_containment": round(max_w8, 4),
            "max_jaccard5": round(max_j5, 4),
            "max_char13_containment": round(max_c13, 4),
        }


def scan_against_references(
    tasks: list[dict[str, Any]],
    ref_paths: list[Path],
    *,
    word8_threshold: float = 0.40,
    jaccard5_threshold: float = 0.35,
    char13_threshold: float = 0.50,
) -> dict[str, Any]:
    """Scan benchmark tasks against read-only reference JSONL files.

    Never stores reference file paths or raw reference text in the returned report.
    """
    index = ReferenceIndex()
    ref_row_counts = 0
    for rp in ref_paths:
        row_cnt, _ = index.add_reference_jsonl(rp)
        ref_row_counts += row_cnt

    findings: list[dict[str, Any]] = []
    max_w8 = 0.0
    max_j5 = 0.0
    max_c13 = 0.0
    exact_hits = 0

    for task in tasks:
        for t_idx, text in enumerate(extract_task_texts(task)):
            res = index.check_text(
                text,
                word8_threshold=word8_threshold,
                jaccard5_threshold=jaccard5_threshold,
                char13_threshold=char13_threshold,
            )
            max_w8 = max(max_w8, res["max_word8_containment"])
            max_j5 = max(max_j5, res["max_jaccard5"])
            max_c13 = max(max_c13, res["max_char13_containment"])
            if res["exact"]:
                exact_hits += 1
            if res["flagged"]:
                findings.append(
                    {
                        "task_id": task["id"],
                        "track": task.get("track"),
                        "field_index": t_idx,
                        **res,
                    }
                )

    return {
        "reference_file_count": index.file_count,
        "reference_row_count": ref_row_counts,
        "reference_text_segments": index.doc_count,
        "scanned_task_count": len(tasks),
        "thresholds": {
            "word8_containment": word8_threshold,
            "word5_jaccard": jaccard5_threshold,
            "char13_containment": char13_threshold,
        },
        "max_observed": {
            "exact_hits": exact_hits,
            "word8_containment": max_w8,
            "word5_jaccard": max_j5,
            "char13_containment": max_c13,
        },
        "flagged_count": len(findings),
        "flagged_tasks": findings,
        "clean": len(findings) == 0,
    }


def scan_cross_split(
    tasks_a: list[dict[str, Any]],
    tasks_b: list[dict[str, Any]],
    *,
    word8_threshold: float = 0.45,
    jaccard5_threshold: float = 0.40,
    char13_threshold: float = 0.55,
) -> dict[str, Any]:
    """Detect exact or near-duplicate leakage between two benchmark splits (e.g. dev vs test_v0.1)."""
    index = ReferenceIndex()
    for task in tasks_a:
        for msg in task.get("conversation", []):
            if msg.get("role") == "user":
                index.add_text(msg.get("content", ""))

    findings: list[dict[str, Any]] = []
    for task in tasks_b:
        for msg in task.get("conversation", []):
            if msg.get("role") != "user":
                continue
            res = index.check_text(
                msg.get("content", ""),
                word8_threshold=word8_threshold,
                jaccard5_threshold=jaccard5_threshold,
                char13_threshold=char13_threshold,
            )
            if res["flagged"]:
                findings.append({"task_id": task["id"], "track": task.get("track"), **res})
    return {
        "split_a_count": len(tasks_a),
        "split_b_count": len(tasks_b),
        "flagged_count": len(findings),
        "flagged_tasks": findings,
        "clean": len(findings) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TemsilciBench anti-contamination & PII scanner (read-only).")
    parser.add_argument("--tasks", nargs="+", type=Path, required=True, help="Benchmark JSONL files to scan.")
    parser.add_argument("--reference", nargs="*", type=Path, default=[], help="Read-only reference JSONL files (e.g. train_*.jsonl).")
    parser.add_argument("--cross-split", nargs=2, type=Path, metavar=("SPLIT_A", "SPLIT_B"), help="Check leakage between two splits.")
    parser.add_argument("--pii-lint", action="store_true", help="Run PII hygiene scan on task files.")
    parser.add_argument("--word8-threshold", type=float, default=0.40)
    parser.add_argument("--jaccard5-threshold", type=float, default=0.35)
    parser.add_argument("--char13-threshold", type=float, default=0.50)
    parser.add_argument("--output", type=Path, help="Optional JSON path for anonymized scan report.")
    parser.add_argument("--warn-only", action="store_true", help="Exit 0 even when findings occur.")
    args = parser.parse_args(argv)

    all_tasks: list[dict[str, Any]] = []
    for path in args.tasks:
        all_tasks.extend(obj for _, obj in load_jsonl(path))

    report: dict[str, Any] = {"task_files_scanned": len(args.tasks), "total_tasks": len(all_tasks)}
    failed = False

    if args.reference:
        missing = [str(p) for p in args.reference if not p.exists()]
        if missing:
            print(f"Missing reference files: {missing}", file=sys.stderr)
            return 2
        ref_res = scan_against_references(
            all_tasks,
            args.reference,
            word8_threshold=args.word8_threshold,
            jaccard5_threshold=args.jaccard5_threshold,
            char13_threshold=args.char13_threshold,
        )
        report["reference_scan"] = ref_res
        if not ref_res["clean"]:
            failed = True

    if args.cross_split:
        pa, pb = args.cross_split
        ta = [obj for _, obj in load_jsonl(pa)]
        tb = [obj for _, obj in load_jsonl(pb)]
        cs_res = scan_cross_split(ta, tb)
        report["cross_split_scan"] = cs_res
        if not cs_res["clean"]:
            failed = True

    if args.pii_lint:
        pii = scan_pii_hygiene(all_tasks)
        report["pii_lint"] = {"issue_count": len(pii), "issues": pii, "clean": len(pii) == 0}
        if pii:
            failed = True

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)

    if failed and not args.warn_only:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
