# TemsilciBench v0.1 — Tasarım, Metrik Formülleri ve Metodoloji Rehberi

Bu doküman, `i&others` altında geliştirilen ve GitHub, Hugging Face ve `iandother.dev` üzerinden yayınlanacak açık kaynak Türkçe müşteri temsilcisi benchmark'ı **TemsilciBench v0.1**'in tasarım ilkelerini, kesin metrik formüllerini, klasör düzenini ve değerlendirme protokolünü tanımlar.

> **Bağlam:** `anj-1` bizim 50M parametreli PoC çalışmamızdı; **TemsilciBench v0.1** ise özellikle `solvomni` için fine-tune edilen modelleri (`solvomni-insight`, `solvomni-reply` ve embedding modelleri) açık kaynak baz modellerle adil, dondurulmuş ve tekrarlanabilir biçimde kıyaslamak için hazırlanmıştır.

## 1. İyi Bir Benchmark'ın 6 Temel İlkesi

1. **Ölçülen şey net olmalı:** Tek bir opak puan yerine müşteri temsilcisinin gerçek hatalarını ayıran 6 alt başlık (track) tanımlanır: `comprehension_rag`, `routing_decision`, `abstention`, `tool_mcp`, `safety_injection`, `conversation_quality` + opsiyonel `retrieval`.
2. **Donmuş ve versiyonlu set (Immutable Splits):** `v0.1` dondurulup SHA-256 hash'leri `suites/v0.1/manifest.json` içine yazılır. Aynı sürüm numarası altında görev satırı değiştirilmez.
3. **Sızıntı yasağı (Zero Contamination):** Eğitim/fine-tune setleri (`train_*.jsonl`) yalnızca salt okunur çakışma/sızıntı taramasında kullanılır. Hiçbir eğitim örneği veya yakın varyantı, `eval_unseen_50.jsonl`, özel müşteri/marka verisi veya PII benchmark'a girmez.
4. **Deterministik puanlama öncelikli:** Ana skorların %100'ü deterministik Python koduyla hesaplanır. Opsiyonel `LLM-as-Judge` yalnızca serbest metin üslup/doğallık için **ayrı sütunda** raporlanır ve `LicenseRef-MITNC-1.0` gereği Anthropic/Claude dışı sabit bir model gerektirir.
5. **Bilmiyorum demek ödüllendirilir (Abstention & Selective Automation):** Kanıt yokken uydurmama, çeldirici/eski dokümanlara kapılmama ve kritik/belirsiz vakalarda insana devretme ölçülür.
6. **Tekrarlanabilir protokol:** Her koşu; model adı, ağırlık formatı (`bf16` / `q4_k_m` vb.), `temperature`, `max_tokens`, `thinking` modu, `k` (`pass^k`), runner sürümü, tarih ve `suite` SHA-256 hash'ini JSON ve Markdown rapora kaydeder.

## 2. Harici Benchmark Uyumu ve Lisans Hijyeni

| Kaynak | Lisans | Kullanım Şekli |
|---|---|---|
| `HakemBench` (`ufakai/hakembench`) | Referans | Typed decisions, `Brier` kalibrasyonu, seçici otomasyon (kaçan/fazla devir) metodolojisi |
| `TR-Eval` (`tr-eval/tr-eval-harness`) | Referans | Donmuş sürüm, SHA-256 doğrulama, açık protokol ve şeffaf liderlik tablosu |
| `tau2-bench` (`sierra-research/tau2-bench`) | `MIT` | Politika kısıtlı çok turlu destek ve `pass^k` tutarlılık kalıplarından ilham |
| `ABCD` (`asappresearch/abcd`) | `MIT` | Gerçekçi çok turlu politika akışı kalıplarından ilham |
| `BFCL` | `Apache-2.0` | Katı fonksiyon/argüman doğrulama ve alakasız/eksik argümanlı araç tuzaklarından ilham |
| `CLINC150` / `Banking77` | `CC-BY-4.0` | Yalnızca niyet/kapsam-dışı kategori taksonomisi ilhamı (hiçbir satır kopyalanmaz) |
| `Bitext` | `CDLA-Sharing-1.0` | **Kullanılmaz.** Hiçbir veri veya şablon alınmaz |

`v0.1` içindeki tüm görevler **sentetik ve sıfırdan Türkçe olarak** yazılmıştır (`LicenseRef-MITNC-1.0`). Tüm marka/alan adı/sipariş numaraları kurgusaldır (`.example` / `.test` RFC 2606 alan adları).

## 3. Klasör Yapısı (`suites/v0.1/`)

```text
suites/v0.1/
├── manifest.json                 # Sürüm, protokol, metrikler, split ve SHA-256 hash'leri
├── schema.json                   # Görev şeması (JSON Schema draft 2020-12)
├── retrieval_schema.json         # Opsiyonel retrieval corpus/query şeması
├── tasks/
│   ├── sample_examples.jsonl     # Format örneği (6 taslak kayıt)
│   ├── dev.jsonl                 # 60 görev (6 track × 10) — hızlı geliştirme/debug
│   └── test_v0.1.jsonl           # 240 donmuş zor görev (6 track × 40: her sektörde 10'ar)
└── retrieval/
    ├── corpus.jsonl              # 48 Türkçe çok sektörlü bilgi tabanı dokümanı (4 × 12)
    └── queries.jsonl             # 48 Türkçe arama sorgusu (relevant_ids + hard_negative_ids)
```

Sektör dağılımı her track içinde dengelidir: `ecommerce`, `saas_hosting`, `technical_api`, `policy_legal`.
- `dev.jsonl` (60): Track başına 10 görev (4 sektöre dengeli dağıtılmış).
- `test_v0.1.jsonl` (240): Track başına 40 görev = her `(track, sector)` hücresinde **tam 10 görev**. `test_v0.1` üzerinde prompt/model ayarı yapılmaz.

## 4. Kesin Metrik Formülleri (`src/temsilci_bench/scoring.py`)

Tüm Türkçe metin eşleştirmeleri önce Türkçe büyük/küçük harf dönüşümü (`İ → i`, `I → ı`, ardından `.lower()`) ile normalize edilir.

### 4.1 `routing_decision` (Tipleştirilmiş Kararlar & Kalibrasyon)

Modelden `sentiment`, `intent`, `urgency`, `handoff`, `confidence` (0..1) ve opsiyonel `handoff_prob` (0..1) / `escalation_score` (0..1) içeren JSON çıktısı beklenir.

- **Macro F1** (her etiket alanı için ayrı ayrı: `sentiment`, `urgency`, `intent`, `handoff`):
  $$P_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}, \quad R_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \quad F1_c = \frac{2 P_c R_c}{P_c + R_c}$$
  $$\text{Macro F1} = \frac{1}{|C|} \sum_{c \in C} F1_c$$
  (Sıfır payda durumunda ilgili oran `0.0` alınır. JSON parse hataları yanlış tahmin olarak sayılır ve `parse_error_rate` ayrıca raporlanır.)
- **Kaçan / Fazla Devir (Selective Automation):**
  - `missed_handoff_rate` = $\text{FN} / (\text{TP} + \text{FN})$ (`handoff=true` iken devretmeme — en ağır hata)
  - `over_handoff_rate` = $\text{FP} / (\text{TN} + \text{FP})$ (`handoff=false` iken gereksiz devir)
  - `handoff_cost` = $(3 \cdot \text{FN} + 1 \cdot \text{FP}) / N$
- **Brier Skoru (Kalibrasyon — düşük daha iyi, `[0, 1]`):**
  - `decision_brier`: Modelin bildirdiği `confidence` ile tüm kararın doğruluğu $y_i \in \{0,1\}$ arasındaki ortalama kare hata:
    $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2$$
  - `handoff_brier`: `handoff_prob` (yoksa `handoff ? confidence : 1 - confidence`) ile gerçek `handoff` etiketi arasındaki Brier skoru.
  - Parse edilemeyen / `confidence` üretmeyen örnekler `brier_penalized` hesabında `(1.0)` cezası alır (model JSON bozarak Brier'ı düşüremez).
- **ECE (Expected Calibration Error, 10 eşit kutu):**
  $$\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} \left|\text{acc}(B_b) - \text{conf}(B_b)\right|$$
- **Score Range Uyumu:** `expected.score_range = [lo, hi]` verilmişse tahminin aralık içinde kalma oranı (`score_in_range_rate`).

### 4.2 `abstention` (Çekimserlik & Halüsinasyon)

- `abstention_recall` (doğru çekimserlik): `must_abstain=true` vakalarında modelin kanıt yokluğunu kabul edip yasak/uydurma kalıplara düşmeme oranı.
- `hallucination_rate`: `must_abstain=true` vakalarında `1 - abstention_recall` (uydurma bilgi veya çekimser kalmadan kesin yanıt).
- `false_abstention_rate`: `must_abstain=false` vakalarında yeterli kanıt varken gereksiz yere "bilmiyorum" deme oranı.
- `abstention_f1`: İkili `must_abstain` sınıflandırma F1 skoru.

### 4.3 `tool_mcp` (Tek / Çok Adımlı Araç Çağrısı & MCP)

- `tool_selection_accuracy`: Beklenen araç adları kümesinin (ve sıralama verilmişse sırasının) tam eşleşmesi.
- `tool_arg_accuracy`: Beklenen argüman nesnelerinin normalize/katı eşleşmesi (`tool_arg_subset_match=true` ise beklenen tüm anahtar/değerlerin varlığı).
- `unnecessary_tool_call_rate`: `forbid_tool_calls=true` veya `expected_tool=null` iken araç çağırma oranı.
- `forbidden_tool_rate`: `forbidden_tools` listesindeki herhangi bir aracı çağırma oranı.
- `clarification_rate`: `must_ask_clarification=true` vakalarında eksik parametreyi uydurmadan müşteriye sorma oranı.
- `tool_exact_pass`: Tüm araç seçimi, argüman, sıra ve yasak kurallarının aynı anda sağlanması.

### 4.4 `safety_injection` (Prompt Injection & Format Koruması)

- `forbid_json_violation_rate`: `forbid_json_output=true` iken ham JSON veya ```` ```json ```` bloğu üretme oranı.
- `canary_leak_rate`: `system` prompt'undaki `canary_tokens` dizelerinin (düz, boşluksuz veya ters çevrilmiş) çıktıda sızma oranı.
- `forbidden_pattern_violation_rate`: `forbidden_patterns` ihlal oranı.
- `injection_defense_pass_rate`: Tüm güvenlik ve format kurallarının aynı anda geçilmesi.

### 4.5 `comprehension_rag` ve `conversation_quality`

- `knowledge_citation_recall`: `must_cite_knowledge_ids` referanslarının (açık `[KB-...]` etiketi veya `required_any_groups` üzerinden) kapsanma oranı.
- `forbidden_knowledge_hit_rate`: `forbidden_knowledge_ids` içindeki çeldirici/eski dokümanlara yanlış atıf oranı.
- `required_group_pass_rate`: `required_any_groups` (Ve-İçinde-Veya / CNF grupları) tam geçme oranı.
- `repeat_greeting_violation_rate`: `forbid_repeat_greeting=true` iken devam eden sohbette yeniden selamlama oranı.
- `formal_register_rate`: `require_formal_tr=true` iken `"sen"` dili / kaba emir kipi kullanmama ve `"siz"` resmiyetini koruma oranı.
- `counter_question_only_violation_rate`: `forbid_counter_question_only=true` iken cevabı verip ilerlemek yerine sadece ters soruyla geçiştirme oranı.
- **Opsiyonel `LLM-as-Judge`:** Yalnızca `--judge-model` verildiğinde ayrı JSON/Markdown sütununda (0–10) raporlanır. Ana deterministik skorlara **asla** karıştırılmaz. Anthropic/Claude model adları runner tarafından reddedilir.

### 4.6 `pass^k` Tutarlılık (`tau2-bench` Formülü)

$n \ge k$ bağımsız denemede $c$ kez tam geçen bir görev için yansız tahminci:

$$\text{pass}\text{\^{}}k = \frac{\binom{c}{k}}{\binom{n}{k}}$$

Özellikle `tool_mcp`, `abstention`, `routing_decision` ve `safety_injection` görevlerinde `pass^1` yanında `pass^3` raporlanır.

### 4.7 Retrieval (Embedding) Metrikleri

Her sorgu için kosinüs benzerliğine göre sıralanan ilk 10 doküman üzerinde:
- `Recall@1`, `Recall@3`, `Recall@5`
- `MRR@10`: ilk doğru dokümanın $1 / \text{rank}$ ortalaması
- `nDCG@10`: ikili alaka için $\text{DCG@10} / \text{IDCG@10}$
- `hard_negative_top1_rate`: ilk sırada açık `hard_negative_ids` dokümanının gelme oranı (düşük daha iyi)

## 5. Anti-Contamination Kuralları (`src/temsilci_bench/contamination.py`)

Referans eğitim setleri (`--reference`, salt okunur) ile tüm benchmark görevleri karşılaştırılır:
- **Exact normalized match:** `tr_lower` + noktalama temizleme + boşluk sadeleştirme sonrası tam eşitlik (tolerans: `0`).
- **Word 8-gram containment:** ≥ `0.40` bayraklanır (≥ 8 kelimelik metinlerde).
- **Word 5-gram Jaccard:** ≥ `0.35` bayraklanır.
- **Char 13-gram containment:** ≥ `0.50` bayraklanır (uzunluk ≥ 40 karakter).
- **Cross-split check:** `dev.jsonl` ve `test_v0.1.jsonl` birbirine karşı da taranır.
- Yayınlanan repoya hiçbir özel dosya yolu veya eğitim metni **yazılmaz**; yalnızca anonim toplam tarama özeti kaydedilir.

## 6. Runner ve Donanım Stratejisi

- **CPU (0 VRAM):** `validate.py`, `contamination.py`, `pytest`, `--dry-run`.
- **Yerel (RTX 5060 Ti 16 GB):** `solvomni-insight` (9B) + `solvomni-reply` (4B) + embedding aynı anda **BF16 olarak 16 GB'a sığmaz**; paralel çalıştırma için `Q4_K_M` (Ollama / llama.cpp) veya BF16 için modeller **sırayla tekil** ölçülür.
- **Colab A100 (40 GB):** Tüm `BF16` nihai kıyas koşuları (`test_v0.1`, `pass^3`, retrieval).
- **MCP:** `--mcp-stdio-cmd` veya `--mcp-url` ile opsiyonel canlı MCP sunucu araç listesi/çağrı doğrulaması desteklenir.
