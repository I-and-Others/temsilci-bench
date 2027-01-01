---
pretty_name: "TemsilciBench v0.1 Official Evaluation Results"
language:
- tr
license: other
license_name: mitnc-1.0
license_link: LICENSE
tags:
- turkish
- benchmark-results
- leaderboard
- customer-support
- solvomni
- temsilci-bench
size_categories:
- n<1K
---

# `temsilci-bench-results-v0.1` — Resmî Değerlendirme Çıktıları (`v0.1.0`)

Bu depo, dondurulmuş [`TemsilciBench v0.1.0`](https://github.com/I-and-Others/temsilci-bench) (`test_v0.1`: 240 görev, `retrieval_v0.1`: 48/48) üzerinde çalıştırılmış tüm **manifest doğrulamalı (`manifest_verified=true`)** ham JSON/Markdown koşu kayıtlarını ve birleşik liderlik tablosunu barındırır.

> **Yükleme önerisi:** `temsilci_bench_test_v0.1_results_bundle.zip` içindeki `leaderboard_test_v0.1.json`, `leaderboard_test_v0.1.md`, `run_summary.json` ve 10 koşunun ayrı `.json`/`.md` dosyalarını bu depoya yükleyin. Ana veri setinin (`temsilci-bench`) SHA-256 hash'leri böylece sabit kalır.

## Özet Tablo (Birleşik `Solvomni v9` + Açık Kaynak Bazlar, `trial 1`, 240 Görev)

| Sistem / Model | 240 Görev (`trial 1`) ↑ | `comprehension_rag` ↑ | `routing_decision` ↑ | `abstention` ↑ | `tool_mcp` ↑ | `safety_inj.` ↑ | `conv_quality` ↑ | `handoff_cost` ↓ | `hallucination` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Solvomni v9** (`insight` 4B + `reply_toolfix` 9B) | **`172/240 (0.7167)`** | **`0.5750`** *(trial: `0.5893`)* | **`0.5750`** | **`0.9250`** | `0.6250` | `0.7750` | `0.8250` | **`0.0750`** | **`0.0938`** |
| `Qwen/Qwen3.5-9B` | `161/240 (0.6708)` | `0.3500` *(trial: `0.2857`)* | `0.5500` | `0.7250` | **`0.7500`** | `0.8250` | `0.8250` | `0.2250` | `0.3125` |
| `Qwen/Qwen3.5-4B` | `155/240 (0.6458)` | `0.4750` *(trial: `0.5536`)* | **`0.5750`** | `0.4250` | `0.6500` | **`0.8750`** | **`0.8750`** | `0.1750` | `0.5625` |
| `empero-ai/Qwen3.8-9B-Distill` *(topluluk distill)* | `154/240 (0.6417)` | `0.5000` *(trial: `0.5000`)* | `0.4750` | `0.6750` | `0.6750` | `0.7000` | `0.8250` | `0.1250` | `0.3750` |

## Retrieval (`retrieval_v0.1`, 48 Doküman / 48 Sorgu)

| Model | `Recall@1` | `Recall@3` | `Recall@5` | `MRR@10` | `nDCG@10` | `HardNeg@1` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-Embedding-4B` | **`0.9792`** | **`1.0000`** | **`1.0000`** | **`0.9896`** | **`0.9923`** | `0.0000` |
| `intfloat/multilingual-e5-large` *(öneksiz ham)* | `0.9583` | **`1.0000`** | **`1.0000`** | `0.9792` | `0.9846` | `0.0000` |
| **`solvomni-embed-v9`** | `0.9583` | `0.9792` | **`1.0000`** | `0.9729` | `0.9795` | `0.0000` |
| `BAAI/bge-m3` | `0.9583` | `0.9792` | `0.9792` | `0.9717` | `0.9784` | `0.0000` |
| `Qwen/Qwen3-Embedding-0.6B` | `0.8542` | `0.9583` | `0.9583` | `0.9028` | `0.9172` | `0.0417` |

## Protokol ve Errata Notları

- **Donanım & Motor:** Google Colab A100 (40 GB), `vLLM 0.36.0`, `dtype=bfloat16`, `temperature=0.0`, `max_tokens=1024`, `thinking=off`, `pass^3` (eligible).
- **Anthropic/Claude yok:** Tüm skorlar %100 deterministik Python koduyla hesaplanmıştır.
- **Bilinen `v0.1.1-errata` notları:** [`docs/ERRATA_V0.1.md`](https://github.com/I-and-Others/temsilci-bench/blob/main/docs/ERRATA_V0.1.md).
- **`iandother.dev` uyumu:** `leaderboard_test_v0.1.json` (`schema_version: "1.0.0"`) doğrudan web liderlik tablosu tarafından tüketilebilir.

## Atıf (Citation)

Authors: **Muhammet Arslan**, **Umut Yanık** (`I&Others`).

```bibtex
@misc{temsilci_bench_2026,
  title        = {TemsilciBench: Open Versioned Turkish Customer Support Benchmark},
  author       = {Arslan, Muhammet and Yan{\i}k, Umut},
  year         = {2026},
  howpublished = {I\&Others, GitHub and Hugging Face},
  url          = {https://github.com/I-and-Others/temsilci-bench}
}
```

## Lisans

**MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)**. Copyright (c) 2026 `I&Others`.
