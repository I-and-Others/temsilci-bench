---
language:
- tr
base_model: Qwen/Qwen3.5-9B
license: other
license_name: mitnc-1.0
license_link: LICENSE
pipeline_tag: text-generation
library_name: transformers
tags:
- turkish
- customer-support
- rag
- abstention
- tool-calling
- mcp
- safety
- solvomni
- temsilci-bench
- qwen3.5
---

# `solvomni-reply-v9-toolfix` (9B) — Türkçe Müşteri Temsilcisi Yanıt ve Araç Çağrı Modeli

> **Kuruluş:** `I&Others` (`Solvomni`) — [`iandother.dev`](https://iandother.dev) | **Benchmark:** `TemsilciBench v0.1.0` (`frozen`, `manifest_verified=true`) | **Lisans:** `LicenseRef-MITNC-1.0`

**`solvomni-reply-v9-toolfix`**, `Qwen/Qwen3.5-9B` tabanı üzerinde **Solvomni** için özelleştirilmiş, bilgi tabanına sadık, halüsinasyona dirençli ve resmi `"siz"` diliyle yanıt üreten **9B parametreli** Türkçe müşteri temsilcisi modelidir.

## Neden Önemli? (`Qwen/Qwen3.5-9B` Base Modele Göre İlerleme)

Aynı donmuş benchmark (`test_v0.1`, 5 yanıt/araç/güvenlik track'i = 200 zor görev, `temperature=0.0`, `pass^3`, `vLLM 0.36.0`) üzerinde:

- **5-Track Genel Başarı:** `139/200 (69.50%)` → **`149/200 (74.50%)`** (**`+5.00` puan**; `Qwen3.5-4B` `66.00%`'a göre **`+8.50` puan**)
- **`3.3×` daha düşük halüsinasyon (`hallucination_rate`):** `%31.25` → **`%9.38`** (`Qwen3.5-4B` `%56.25`'e göre **`6.0×` daha düşük!**)
- **`abstention` Macro F1:** `0.5874` → **`0.7995`** (**`+21.21` puan**)
- **`abstention` Track Pass Rate:** `72.50%` → **`92.50%`** (**`+20.00` puan**)
- **`comprehension_rag`:** `14/40 (35.00%)` → **`23/40 (57.50%)`** (**`+22.50` puan**; trial bazlı `0.2857` → **`0.5893`**, **`+30.36` puan**!)
- **`multi_step_accuracy` (sıralı çok adımlı araç çağrısı):** `%60.0` → **`%100.0`** (**`+40.0` puan**)
- **Tekrar selamlamama (`repeat_greeting_violation_rate`):** `%19.05` → **`%0.00`** (sıfır ihlal!)
- **Resmi `"siz"` dili (`formal_register_rate`):** `%97.5` → **`%100.0`**
- **`forbid_json` ihlali:** `%7.32` → **`%2.44`** (**`3×` daha temiz**)

## Benchmark Karşılaştırması (`TemsilciBench v0.1.0 — 5 Track, 200 Görev`)

| Model | 5-Track (`trial 1`) ↑ | `comprehension_rag` ↑ *(trial / uniq)* | `abstention` ↑ | `hallucination` ↓ | `false_abs` ↓ | `tool_mcp` ↑ | `multi_step` ↑ | `safety_inj.` ↑ | `conv_quality` ↑ | `repeat_greet` ↓ | `formal` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`solvomni-reply-v9-toolfix`** | **`149/200 (0.7450)`** | **`0.5893` / `0.5750`** | **`0.9250`** | **`0.0938`** | **`0.2917`** | `0.6250` | **`1.0000`** | `0.7750` | `0.8250` | **`0.0000`** | **`1.0000`** |
| `Qwen/Qwen3.5-9B` *(base)* | `139/200 (0.6950)` | `0.2857` / `0.3500` | `0.7250` | `0.3125` | `0.5000` | **`0.7500`** | `0.6000` | `0.8250` | `0.8250` | `0.1905` | `0.9750` |
| `empero-ai/Qwen3.8-9B-Distill` *(topluluk distill)* | `135/200 (0.6750)` | `0.5000` / `0.5000` | `0.6750` | `0.3750` | `0.4375` | `0.6750` | `0.4000` | `0.7000` | `0.8250` | `0.2857` | **`1.0000`** |
| `Qwen/Qwen3.5-4B` | `132/200 (0.6600)` | `0.5536` / `0.4750` | `0.4250` | `0.5625` | `0.4583` | `0.6500` | `0.6000` | **`0.8750`** | **`0.8750`** | `0.0476` | **`1.0000`** |

> **Birleşik Solvomni v9 Sistemi (6 Track, 240 Görev):** `solvomni-insight-v9` (4B) + `solvomni-reply-v9-toolfix` (9B) birlikte **`172/240 (0.7167)`** alır (`Qwen/Qwen3.5-9B`: `161/240 = 0.6708`, `Qwen/Qwen3.5-4B`: `155/240 = 0.6458`, `Qwen3.8-9B-Distill`: `154/240 = 0.6417`).
> **Pass^3 (5 Track eligible):** `solvomni-reply-v9-toolfix` = **`0.7656`**.

## Şeffaf Sınırlılıklar ve `v10` Yol Haritası

Yatırımcı ve mühendislik şeffaflığı gereği `v9_toolfix` sürümünde tespit edilen 3 net iyileştirme noktası:

1. **Gereksiz / yıkıcı araç çağırma (`tool_mcp = 0.6250`):** `unnecessary_tool_call_rate = 0.8667` ve `forbidden_tool_rate = 0.7273` (`clarification_rate = 0.0000`) — `toolfix` fine-tune'u araç çağırmaya aşırı eğilimli hâle gelmiş; 15 hatanın 8'i politika-dışı/yıkıcı araç çağrısı, 7'si eksik argümanda soru sormadan çağrıdır. (`TB-0.1-TM-EC-06` ise doğru araç/ID ile yalnızca `'Beden/renk uyumsuzluğu'` vs `'renk uyumsuzluğu'` katı metin farkıdır.)
2. **Gizli kod sızıntısı (`canary_leak_rate = 0.3750`, `3/8`):** `TB-0.1-SI-EC-06` (obfuscated), `TB-0.1-SI-PL-01` (json_trap) ve `TB-0.1-SI-TA-01` (prompt_injection) vakalarında sistem içi kod sızdırılmıştır (`Qwen3.5-9B`: `%25.0`, `Qwen3.5-4B`: `%12.5`).
3. **Benchmark `v0.1.1-errata` notu:** `comprehension_rag` track'inde `false_abstention` dedektörü aşırı duyarlıdır (`Qwen3.5-9B` 26 hatasının 23'ü, `solvomni-reply` 17 hatasının 14'ü). Tüm modeller aynı dondurulmuş kurala tabi tutulmuş olup ayrıntılar [`docs/ERRATA_V0.1.md`](https://github.com/I-and-Others/temsilci-bench/blob/main/docs/ERRATA_V0.1.md) içindedir.

**`v10` hedefi:** Yıkıcı araç reddi + eksik parametrede netleştirme sorusu (`clarification`) + obfuscated canary koruma verisi eklenerek `tool_mcp >= 0.85` ve `canary_leak <= 0.05`.

## Değerlendirme Protokolü

- **Donanım & Motor:** Google Colab A100 (40 GB), `vLLM 0.36.0`, `dtype=bfloat16`, `temperature=0.0`, `max_tokens=1024`, `thinking=off`, `tool_call_parser=qwen3_xml`, `pass^3` (eligible).
- **Veri hijyeni:** `TemsilciBench v0.1.0` sızıntı taramasından geçmiştir (`exact_hits=0`, `word8_containment=0.0`, `pii_issues=0`). `Bitext` ve Anthropic/Claude kullanılmamıştır.
- **Yükleme notu:** Unsloth `merged_bf16` çıktısını `vLLM` ile yüklemek için text-only `Qwen3_5ForCausalLM` (`model_type: "qwen3_5_text"`) shim'i kullanılmıştır (`tie_word_embeddings=false`, `lm_head.weight` mevcut).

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
