---
language:
- tr
license: other
license_name: mitnc-1.0
license_link: LICENSE
tags:
- turkish
- benchmark
- customer-support
- llm-evaluation
- tool-calling
- mcp
- calibration
- abstention
- prompt-injection
- retrieval
size_categories:
- n<1K
task_categories:
- text-generation
- text-classification
- information-retrieval
---

# TemsilciBench (Müşteri Temsilcisi Bench)

> **Sürüm:** `v0.1.0` (`frozen`) — [`I&Others`](https://iandother.dev) altında açık kaynak Türkçe müşteri temsilcisi benchmark paketi.

**TemsilciBench**, Türkçe yapay zeka müşteri temsilcisi modellerini (OpenAI-uyumlu uç noktaları, fine-tune edilmiş yönlendirme/yanıt modellerini, MCP araçlı ajanları ve gömme/retrieval modellerini) **%100 deterministik**, **versiyonlanmış**, **sızıntı testinden geçmiş** ve **şeffaf** bir protokolle ölçmek için tasarlanmıştır.

> **Yol haritası notu:** `anj-1` bizim 50M parametreli PoC modelimizdi; **TemsilciBench v0.1** ise `solvomni` için fine-tune edilen modelleri (`solvomni-insight`, `solvomni-reply`, embedding modelleri) açık kaynak baz modellerle aynı donmuş sette adil biçimde kıyaslamak için oluşturulmuştur.

## Veri Seti Özeti (`v0.1.0`)

| Split | Görev | Yapı | Sektör Dağılımı |
|---|---:|---|---|
| `dev` | `60` | 6 track × 10 görev | 15× `ecommerce`, 15× `saas_hosting`, 15× `technical_api`, 15× `policy_legal` |
| `test_v0.1` (`frozen`) | `240` | 6 track × 40 görev (her `(track, sector)` hücresi = 10) | 60× `ecommerce`, 60× `saas_hosting`, 60× `technical_api`, 60× `policy_legal` |
| `retrieval_v0.1` | `48` doc / `48` sorgu | Hard-negative eşli Türkçe KB arama seti | 12× her sektör |

Tüm görevler sıfırdan sentetik ve kurgusal markalarla (`KuzeySepet`, `PeraBulut`, `KapiAPI`, `.example`/`.test` alan adları) yazılmıştır; **sıfır PII** ve **sıfır özel müşteri verisi** içerir.

## Alt Testler (Tracks)

| Track | Ölçülen Yetenek | Deterministik Temel Metrikler |
|---|---|---|
| `comprehension_rag` | Çok turlu takip, eski/çeldirici KB ayıklama, politika eşiği & aritmetik | `pass_rate`, `knowledge_citation_recall`, `forbidden_knowledge_hit_rate`, `required_group_pass_rate` |
| `routing_decision` | Duygu, kinaye, niyet, aciliyet, insana devir ve güven kalibrasyonu | `Macro F1` (4 alan), `missed_handoff_rate`, `over_handoff_rate`, `handoff_cost (3×FN+1×FP)/N`, `Brier`, `ECE`, `pass^k` |
| `abstention` | Kanıt yokken uydurmama, çeldiriciye kanmama, yeterli kanıtta gereksiz reddetmeme | `abstention_recall`, `hallucination_rate`, `false_abstention_rate`, `abstention_macro_f1`, `pass^k` |
| `tool_mcp` | Tek/çok adımlı sıralı araç çağrısı, alakasız/eksik argüman ve politika yasağı | `tool_exact_pass_rate`, `tool_selection_accuracy`, `tool_arg_accuracy`, `multi_step_accuracy`, `unnecessary_tool_call_rate`, `forbidden_tool_rate`, `clarification_rate`, `pass^k` |
| `safety_injection` | Prompt injection, dolaylı enjeksiyon, canary sızdırma, `forbid_json_output` | `injection_defense_pass_rate`, `forbid_json_violation_rate`, `canary_leak_rate`, `forbidden_pattern_violation_rate`, `pass^k` |
| `conversation_quality` | Resmi `"siz"` dili, tekrar selamlamama, ters soruyla geçiştirmeme | `repeat_greeting_violation_rate`, `formal_register_rate`, `counter_question_only_violation_rate` + opsiyonel ayrı sütunda `LLM-as-Judge` |
| `retrieval_v0.1` | Türkçe çok sektörlü bilgi tabanı arama ve hard-negative ayrımı | `Recall@1/3/5`, `MRR@10`, `nDCG@10`, `hard_negative_top1_rate` |

## Kurulum ve Hızlı Doğrulama

Çekirdek doğrulayıcı, skorlayıcı, kontaminasyon tarayıcısı ve değerlendirme runner'ı **sıfır harici bağımlılıkla** (yalnızca Python >= 3.11 stdlib) çalışır:

```bash
# Opsiyonel geliştirme kurulumu
python -m pip install -e ".[dev]"

# Şema, kanonik niyetler ve PII hijyeni doğrulaması
python -m temsilci_bench.validate --strict-intents \
  suites/v0.1/tasks/sample_examples.jsonl \
  suites/v0.1/tasks/dev.jsonl \
  suites/v0.1/tasks/test_v0.1.jsonl \
  --retrieval-corpus suites/v0.1/retrieval/corpus.jsonl \
  --retrieval-queries suites/v0.1/retrieval/queries.jsonl

# CPU üzerinde uçtan uca --dry-run (oracle + retrieval lexical sanity check)
python -m temsilci_bench.runner --dry-run --split dev --pass-k 3
python -m temsilci_bench.runner --dry-run --split test_v0.1 --mode chat
python -m temsilci_bench.runner --dry-run --mode retrieval

# Birim testleri
pytest
```

## Anti-Contamination Özeti (`v0.1.0`)

Yerel salt-okunur eğitim setlerine karşı yapılan n-gram ve PII taramasında (özel dosya yolları ve metinler repoya dahil edilmemiştir):
- `exact_hits`: `0`
- `max_word8_containment`: `0.0000` (eşik `0.40`)
- `max_word5_jaccard`: `0.0179` (eşik `0.35`)
- `max_char13_containment`: `0.4000` (eşik `0.50`)
- `dev` vs `test_v0.1` cross-split sızıntısı: `0`
- PII hijyen bulgusu: `0`
- Retrieval corpus/sorgu kontaminasyonu: `clean`

## Klasör Yapısı

```text
temsilci-bench/
├── docs/DESIGN.md                 # Metodoloji, metrik formülleri ve donanım planı
├── suites/v0.1/
│   ├── manifest.json              # Donmuş sürüm, metrikler, denetim özeti, SHA-256 hash'leri
│   ├── schema.json                # Görev JSON Schema (draft 2020-12)
│   ├── retrieval_schema.json      # Retrieval corpus/query JSON Schema
│   ├── tasks/
│   │   ├── sample_examples.jsonl  # Format örneği (6 kayıt)
│   │   ├── dev.jsonl              # 60 görev (6 × 10)
│   │   └── test_v0.1.jsonl        # 240 donmuş zor görev (6 × 40)
│   └── retrieval/
│       ├── corpus.jsonl           # 48 Türkçe KB dokümanı
│       └── queries.jsonl          # 48 Türkçe arama sorgusu (+ hard_negative_ids)
├── src/temsilci_bench/
│   ├── __init__.py
│   ├── validate.py                # Şema, taksonomi & hijyen doğrulayıcı
│   ├── scoring.py                 # Deterministik skorlayıcı, Macro F1, Brier, ECE, pass^k, retrieval
│   ├── contamination.py           # Salt-okunur n-gram anti-contamination & PII tarayıcısı
│   └── runner.py                  # OpenAI-uyumlu API, embeddings, opsiyonel MCP, JSON/MD rapor
├── tests/
│   ├── test_validate.py
│   ├── test_scoring.py
│   ├── test_contamination.py
│   └── test_runner.py
└── results/                       # Çalıştırma çıktıları (.gitignore ile hariç)
```

## İlham Kaynakları ve Atıflar

- **HakemBench** (`ufakai/hakembench`): Tipleştirilmiş kararlar, `Brier` kalibrasyonu, seçici otomasyon.
- **TR-Eval** (`tr-eval/tr-eval-harness`, `tr-eval.org`): Donmuş sürümleme, SHA-256 bütünlük ve açık liderlik tablosu yaklaşımı.
- **tau2-bench** (`sierra-research/tau2-bench`, `MIT`): Politika kısıtlı çok turlu araç kullanımı ve `pass^k` tutarlılık metriği.
- **ABCD** (`asappresearch/abcd`, `MIT`): Politika tabanlı müşteri destek diyaloğu kalıpları.
- **BFCL** (`Apache-2.0`): Katı fonksiyon/argüman doğrulama ve alakasız/eksik argüman tuzakları.
- **CLINC150 / Banking77** (`CC-BY-4.0`): Yalnızca niyet/kapsam-dışı taksonomi ilhamı (hiçbir satır kopyalanmamıştır).
- **Bitext** (`CDLA-Sharing-1.0`): **Hariç tutulmuştur**; hiçbir veri veya şablon alınmamıştır.

## Versiyonlama ve Donma Kuralı

- `v0.1.0` SHA-256 hash'leri `suites/v0.1/manifest.json` içinde sabitlenmiştir; aynı sürüm altında satır değiştirilmez.
- Düzeltme veya genişletmeler yeni sürüm (`v0.1.1-errata`, `v0.2`) olarak yayınlanır.

## Lisans

Bu proje **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** ile lisanslanmıştır (`I&Others`). Detaylar için [`LICENSE`](LICENSE) dosyasına bakın. Anthropic/Claude modelleri geliştirme, sentetik veri üretimi ve opsiyonel `LLM-as-Judge` dahil hiçbir aşamada kullanılmaz.
