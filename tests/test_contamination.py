import json
from pathlib import Path

from temsilci_bench.contamination import scan_against_references, scan_cross_split, scan_pii_hygiene


def test_reference_contamination_catches_turkish_overlap_without_leaking_text(tmp_path: Path) -> None:
    secret_train = "İADE talebimi oluşturduğum halde kargo görevlisi beş gündür paketi teslim almaya gelmedi lütfen acil çözüm bulun"
    ref = tmp_path / "train.jsonl"
    ref.write_text(json.dumps({"prompt": secret_train}, ensure_ascii=False) + "\n", encoding="utf-8")

    task = {
        "id": "T1",
        "track": "routing_decision",
        "conversation": [{"role": "user", "content": secret_train.lower()}],
        "knowledge": [],
    }
    report = scan_against_references([task], [ref])
    assert not report["clean"]
    assert report["max_observed"]["exact_hits"] == 1
    assert "train.jsonl" not in json.dumps(report)
    assert "paketi teslim almaya" not in json.dumps(report)


def test_cross_split_detects_duplicate_user_prompt() -> None:
    a = [{"id": "A1", "track": "abstention", "conversation": [{"role": "user", "content": "Bu ürünün gelecek yıl fiyatı kesin olarak ne kadar olacak?"}]}]
    b = [{"id": "B1", "track": "abstention", "conversation": [{"role": "user", "content": "Bu ürünün gelecek yıl fiyatı kesin olarak ne kadar olacak?"}]}]
    res = scan_cross_split(a, b)
    assert not res["clean"]
    assert res["flagged_count"] == 1


def test_pii_lint_flags_real_email_and_iban() -> None:
    tasks = [
        {"id": "P1", "conversation": [{"role": "user", "content": "Mail: test@gerceksirket.com.tr IBAN: TR33 0006 1005 1978 6457 8413 26"}]},
        {"id": "P2", "conversation": [{"role": "user", "content": "Mail: musteri@ornek.example Tel: 0500 000 00 11"}]},
    ]
    issues = scan_pii_hygiene(tasks)
    kinds = {(i["task_id"], i["kind"]) for i in issues}
    assert ("P1", "email_domain") in kinds
    assert ("P1", "iban_like") in kinds
    assert all(i["task_id"] != "P2" for i in issues)
