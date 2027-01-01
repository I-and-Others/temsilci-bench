---
language:
- tr
# TODO: Yayınlamadan önce eğitimin dayandığı tam taban model HF ID'sini girin
base_model: <base-model-id>
license: other
license_name: mitnc-1.0
license_link: LICENSE
pipeline_tag: feature-extraction
library_name: sentence-transformers
tags:
- turkish
- embeddings
- retrieval
- rag
- customer-support
- solvomni
- temsilci-bench
---

# `solvomni-embed-v9` — Türkçe Müşteri Destek Bilgi Tabanı (RAG) Gömme Modeli

> **Kuruluş:** `I&Others` (`Solvomni`) — [`iandother.dev`](https://iandother.dev) | **Benchmark:** `TemsilciBench v0.1.0` (`retrieval_v0.1`, `frozen`) | **Lisans:** `LicenseRef-MITNC-1.0`

**`solvomni-embed-v9`**, Türkçe çok sektörlü (`ecommerce`, `saas_hosting`, `technical_api`, `policy_legal`) müşteri destek bilgi tabanı araması ve zor çeldirici (hard-negative) ayrımı için eğitilmiş gömme (embedding) modelidir.

## Benchmark Karşılaştırması (`TemsilciBench retrieval_v0.1`, 48 Doküman / 48 Sorgu, BF16)

Tüm modeller aynı Colab A100 (40 GB) ortamında `vLLM 0.36.0` (`--runner pooling`) ve `manifest_verified=true` ile ölçülmüştür.

| Model | `Recall@1` ↑ | `Recall@3` ↑ | `Recall@5` ↑ | `MRR@10` ↑ | `nDCG@10` ↑ | `HardNeg@1` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-Embedding-4B` | **`0.9792`** | **`1.0000`** | **`1.0000`** | **`0.9896`** | **`0.9923`** | **`0.0000`** |
| `intfloat/multilingual-e5-large` *(öneksiz ham)* | `0.9583` | **`1.0000`** | **`1.0000`** | `0.9792` | `0.9846` | **`0.0000`** |
| **`solvomni-embed-v9`** | `0.9583` | `0.9792` | **`1.0000`** | `0.9729` | `0.9795` | **`0.0000`** |
| `BAAI/bge-m3` | `0.9583` | `0.9792` | `0.9792` | `0.9717` | `0.9784` | **`0.0000`** |
| `Qwen/Qwen3-Embedding-0.6B` | `0.8542` | `0.9583` | `0.9583` | `0.9028` | `0.9172` | `0.0417` |

*(Kuru kontrol — TF-IDF lexical baseline: `Recall@1 = 0.8542`, `MRR@10 = 0.8872`, `nDCG@10 = 0.8998`.)*

## Öne Çıkan Bulgular

- **`BAAI/bge-m3` üstünde:** `nDCG@10` (`0.9795` vs `0.9784`), `MRR@10` (`0.9729` vs `0.9717`) ve `Recall@5` (**`1.0000`** vs `0.9792`).
- **`Qwen/Qwen3-Embedding-0.6B`'ye göre büyük fark:** `Recall@1` **`+10.41` puan**, `nDCG@10` **`+6.23` puan**, `HardNeg@1` `0.0417` → **`0.0000`**.
- **Sıfır hard-negative hatası:** `48/48` sorguda çeldirici doküman hiçbir zaman 1. sıraya yerleşmemiştir.

## Şeffaf Sınırlılıklar

- **Yükleme öncesi TODO:** YAML frontmatter içindeki `base_model: <base-model-id>` alanını eğitimde kullanılan tam taban model kimliğiyle güncelleyin.
- **Önek şeffaflığı:** `intfloat/multilingual-e5-large` varsayılan runner'da `query:/passage:` öneki olmadan ham çalıştırılmıştır (`embedding_prefix_mode: "raw_no_prefix"`).
- **Tavan etkisi:** `retrieval_v0.1` görece kısa dokümanlardan (ort. 123 karakter) oluştuğu için ilk 4 model `0.978–0.992 nDCG@10` bandında kümelenmiştir. `TemsilciBench v0.2`'de uzun çok-paragraflı dokümanlar ve çapraz-sektör hard-negative eşleriyle ayrım gücü artırılacaktır.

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

Bu model **MIT + NO CLAUDE License (`LicenseRef-MITNC-1.0`)** ile lisanslanmıştır. Copyright (c) 2026 `I&Others`. Detaylar için `LICENSE` dosyasına bakın. Anthropic/Claude ve `Bitext` (`CDLA-Sharing-1.0`) hiçbir aşamada kullanılmamıştır.
