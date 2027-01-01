---
language:
- tr
base_model: Qwen/Qwen3.5-4B
license: other
license_name: mitnc-1.0
license_link: LICENSE
pipeline_tag: text-generation
library_name: transformers
tags:
- turkish
- customer-support
- routing
- escalation
- calibration
- structured-output
- json
- solvomni
- temsilci-bench
- qwen3.5
---

# `solvomni-insight-v9` (4B) — Türkçe Müşteri Destek Analiz, Yönlendirme ve Devir Modeli

> **Kuruluş:** `I&Others` (`Solvomni`) — [`iandother.dev`](https://iandother.dev) | **Benchmark:** `TemsilciBench v0.1.0` (`frozen`, `manifest_verified=true`) | **Lisans:** `LicenseRef-MITNC-1.0`

**`solvomni-insight-v9`**, `Qwen/Qwen3.5-4B` tabanı üzerinde **Solvomni** müşteri destek yönlendirme hattı için özelleştirilmiş, BF16 formatında çalışan **4B parametreli** Türkçe karar ve kalibrasyon modelidir. Müşteri konuşmalarını okuyarak tek geçerli JSON içinde `sentiment`, `intent`, `urgency`, `handoff`, `confidence` ve `escalation_score` döndürür.

## Neden Önemli? (`Qwen/Qwen3.5-4B` Base Modele Göre İlerleme)

Aynı donmuş benchmark (`test_v0.1`, `routing_decision`, 40 zor görev, `temperature=0.0`, `pass^3`, `vLLM 0.36.0`) üzerinde:

- **`2.3×` daha düşük operasyonel devir maliyeti (`handoff_cost`):** `0.1750` → **`0.0750`** (`Qwen3.5-9B`: `0.2250` — **`3.0×` daha düşük!**)
- **Sıfır gereksiz insana devir (`over_handoff_rate`):** `%5.26` → **`%0.00`** (`Qwen3.5-9B`: `%15.79`)
- **`2×` daha az kritik vaka kaçırma (`missed_handoff_rate`):** `%9.52` → **`%4.76`** (`21` kritik vakada yalnızca `1` kaçırma!)
- **`urgency` Macro F1:** `0.6030` → **`0.8013`** (**`+19.83` puan**; `Qwen3.5-9B` `0.6759`'a göre **`+12.54` puan**)
- **`handoff` Macro F1:** `0.9250` → **`0.9750`** (`39/40`, **`+5.00` puan**; `Qwen3.5-9B` `0.8419`'a göre **`+13.31` puan**)
- **`handoff_brier` kalibrasyonu:** `0.0594` → **`0.0381`** (**`%36` iyileşme**; `Qwen3.5-9B`: `0.0763` — **`2×` daha iyi**)
- **`100%` geçerli JSON çıktısı:** `parse_error_rate = 0.0000` (`40/40`)

## Benchmark Karşılaştırması (`TemsilciBench v0.1.0 — routing_decision`)

| Model | Boyut | `handoff` F1 ↑ | `urgency` F1 ↑ | `sentiment` F1 ↑ | `intent` F1 ↑ | `missed_handoff` ↓ | `over_handoff` ↓ | `handoff_cost` ↓ | `handoff_brier` ↓ | `decision_brier` ↓ | `ECE` ↓ | `score_range` ↑ | `pass^3` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`solvomni-insight-v9`** | **4B** | **`0.9750`** (`39/40`) | **`0.8013`** (`35/40`) | `0.8353` (`34/40`) | `0.5664` (`28/40`) | **`0.0476`** | **`0.0000`** | **`0.0750`** | **`0.0381`** | **`0.3678`** | **`0.3568`** | **`0.8500`** | **`0.5750`** |
| `Qwen/Qwen3.5-4B` *(base)* | 4B | `0.9250` (`37/40`) | `0.6030` (`33/40`) | `0.8340` (`34/40`) | **`0.7265`** (`31/40`) | `0.0952` | `0.0526` | `0.1750` | `0.0594` | `0.3796` | `0.3705` | `0.8000` | **`0.5750`** |
| `Qwen/Qwen3.5-9B` | 9B | `0.8419` (`33/40`) | `0.6759` (`33/40`) | `0.8441` (`33/40`) | `0.7158` (`31/40`) | `0.0952` | `0.1579` | `0.2250` | `0.0763` | `0.4029` | `0.4045` | `0.8000` | `0.5500` |
| `empero-ai/Qwen3.8-9B-Distill` *(topluluk distill)* | 9B | `0.9246` (`37/40`) | `0.5770` (`32/40`) | **`0.8633`** (`34/40`) | `0.6126` (`28/40`) | **`0.0476`** | `0.1053` | `0.1250` | `0.0849` | `0.4687` | `0.4768` | `0.7500` | `0.4750` |

> **Solvomni v9 Sistem Skoru:** `solvomni-insight-v9` (`routing_decision`) + `solvomni-reply-v9-toolfix` (diğer 5 track) birlikte ölçüldüğünde 240 görevlik `test_v0.1` (`trial 1`) üzerinde **`172/240 (0.7167)`** ile `Qwen/Qwen3.5-9B` (`161/240 = 0.6708`), `Qwen/Qwen3.5-4B` (`155/240 = 0.6458`) ve `empero-ai/Qwen3.8-9B-Distill` (`154/240 = 0.6417`) modellerinin tamamının önündedir.

## Şeffaf Sınırlılıklar ve `v10` Yol Haritası

- **`intent_macro_f1` (`0.5664`, doğruluk `28/40 = 70.0%`):** Devir ve aciliyette açık ara lider olmasına rağmen 16 kanonik niyet ayrımında `Qwen/Qwen3.5-4B` (`0.7265`) gerisindedir.
  - 12 hatanın 5'i yalnızca iki sınırdadır: `out_of_scope` (`→ general_info` ×2, `policy_inquiry` ×1) ve `api_integration → technical_bug` (×2).
  - Ayrıca `test_v0.1`'de 6 niyet sınıfı `n=1` örnekle temsil edildiğinden tek hata Macro F1'i ~6.25 puan etkiler (`v0.2`'de dengelenecektir).
- **`v10` planı:** `out_of_scope` ve `api_integration`/`technical_bug` karşılaştırmalı eğitim örnekleri + çoklu `positive`/`medium` duygu/aciliyet kalibrasyonu.

## Değerlendirme Protokolü

- **Donanım & Motor:** Google Colab A100 (40 GB), `vLLM 0.36.0`, `dtype=bfloat16`, `temperature=0.0`, `max_tokens=1024`, `thinking=off`, `pass^3`.
- **Veri hijyeni:** `TemsilciBench v0.1.0` eğitim setine karşı salt-okunur n-gram sızıntı taramasından geçmiştir (`exact_hits=0`, `word8_containment=0.0`, `pii_issues=0`). `Bitext` (`CDLA-Sharing-1.0`) ve Anthropic/Claude hiçbir aşamada kullanılmamıştır.
- **Yükleme notu:** Bu checkpoint Unsloth `merged_bf16` olarak dışa aktarıldığından `vLLM` ile text-only `Qwen3_5ForCausalLM` (`model_type: "qwen3_5_text"`) olarak servis edilirken yalnızca metin tensörleri (`model.layers.*`, `model.embed_tokens.*`, `model.norm.*`) yüklenmelidir (hazır shim: [`temsilci-bench/notebooks/temsilci_bench_colab.ipynb`](https://github.com/I-and-Others/temsilci-bench/blob/main/notebooks/temsilci_bench_colab.ipynb)).

## Atıf (Citation)

Authors: **Muhammet Arslan**, **Umut Yanık** (`I&Others`).

```bibtex
@misc{solvomni_v9_2026,
  title        = {Solvomni v9: Specialized Turkish Customer Support Models Evaluated on TemsilciBench v0.1},
  author       = {Arslan, Muhammet and Yan{\i}k, Umut},
  year         = {2026},
  howpublished = {I\&Others, GitHub and Hugging Face},
  url          = {https://github.com/I-and-Others/temsilci-bench}
}
```

## Lisans

Bu model **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** ile lisanslanmıştır. Copyright (c) 2026 `I&Others`. Detaylar için `LICENSE` dosyasına bakın. Anthropic/Claude modelleri geliştirme, sentetik veri üretimi ve değerlendirme dahil hiçbir aşamada kullanılmaz.
