# TemsilciBench v0.1 — Yayın Kontrol Listesi (GitHub, Hugging Face, `iandother.dev`)

> **Sürüm:** `v0.1.0` (`frozen`) | **Lisans:** `LicenseRef-MITNC-1.0` (`I&Others`)
> **Durum:** Teknik altyapı & doğrulama hazır; gerçek GPU değerlendirme koşuları (Colab) ve kamuya açık yükleme adımları aşağıda izlenir.

---

## 1. Tamamlanan / Hazır Öğeler

- [x] `suites/v0.1/` donduruldu ve tüm 7 dosyanın SHA-256 hash'leri `suites/v0.1/manifest.json` içine sabitlendi.
- [x] `python -m temsilci_bench.validate --strict-intents ...` (sample=6, dev=60, test_v0.1=240, corpus=48, queries=48) sıfır hatayla geçti.
- [x] Salt-okunur anti-contamination taraması temiz (`exact_hits=0`, `word8_containment=0.0`, `word5_jaccard=0.0179`, `char13_containment=0.40`, `cross_split=0`, `pii_issues=0`).
- [x] Özel yerel dosya yolu, marka adı, müşteri verisi ve iç ayrılmış test setleri repodan hariç tutuldu.
- [x] `Bitext` (`CDLA-Sharing-1.0`) hariç tutuldu; yalnızca `MIT` / `Apache-2.0` / `CC-BY-4.0` ilham kaynakları atıfla belgelendi.
- [x] Anthropic/Claude modelleri geliştirme, sentetik veri, inceleme ve opsiyonel `LLM-as-Judge` dahil tüm aşamalardan dışlandı (`runner.py` bunu çalışma zamanında reddeder).
- [x] `LICENSE` (`LicenseRef-MITNC-1.0`) ve `pyproject.toml` lisans beyanı mevcut.
- [x] Otomatik VRAM profilleyen Colab değerlendirme notebook'u (`notebooks/temsilci_bench_colab.ipynb`) hazırlandı.
- [x] Birleşik liderlik tablosu & en çok hata yapılan 20 görev raporlayıcısı (`src/temsilci_bench/leaderboard.py`) ve testleri eklendi.
- [x] `v0.1` eleştirel denetimi ve `v0.2` yol haritası (`docs/V0.2_RESEARCH.md`) + dondurulmamış taslak örnekler (`suites/v0.2-draft/`) hazırlandı.

---

## 2. GitHub Yayın Adımları

- [ ] Tüm yeni dosyaları gözden geçirip `git status` / `git diff` içinde gizli anahtar, yerel makine yolu veya marka sızıntısı olmadığını son kez doğrula.
- [ ] `python -m pytest -v` ve `validate` komutlarını çalıştır; `suites/v0.1/manifest.json` SHA-256 değerlerinin değişmediğini doğrula.
- [ ] `results/` altındaki geçici `dry_*` veya özel test çıktılarını commit etme (`.gitignore` zaten `results/*` hariç tutar; yalnızca seçilen kamuya açık sonuçları ayrı `results-v0.1` deposuna veya release ekine koy).
- [ ] `v0.1.0` Git etiketi (`git tag v0.1.0`) ve GitHub Release notlarını oluştur:
  - Özet tablo (`dev=60`, `test_v0.1=240`, `retrieval=48/48`)
  - SHA-256 bütünlük listesi (`manifest.json` bağlantısı)
  - `LicenseRef-MITNC-1.0` özeti ve Anthropic/Claude hariç beyanı
  - Bilinen `v0.1` sınırlılıkları için `docs/V0.2_RESEARCH.md` bağlantısı
- [ ] (Önerilen) GitHub Actions CI workflow'u ekle: her PR'da `pytest`, `validate --strict-intents` ve `manifest.json` SHA-256 kontrolü çalıştırsın (GPU gerektirmez, CPU stdlib).

---

## 3. Hugging Face Dataset Kartı ve Yükleme Kontrolü

`README.md` hâlihazırda Hugging Face YAML frontmatter içeriyor; yükleme öncesi aşağıdakileri tamamla:

- [ ] **YAML frontmatter denetimi:**
  - `pretty_name: "TemsilciBench (Müşteri Temsilcisi Bench)"` ekle.
  - `license: other`, `license_name: mitnc-1.0`, `license_link: LICENSE` alanlarının HF arayüzünde doğru göründüğünü kontrol et.
  - `size_categories: n<1K` (toplam 306 görev + 48/48 retrieval), `language: [tr]`, `task_categories`, `tags` güncel.
  - **`configs` / `data_files` bloğu ekle** (`datasets.load_dataset(...)` doğrudan çalışsın diye):
    - `default`: `dev` → `suites/v0.1/tasks/dev.jsonl`, `test` → `suites/v0.1/tasks/test_v0.1.jsonl`, `sample` → `suites/v0.1/tasks/sample_examples.jsonl`
    - `retrieval`: `corpus` → `suites/v0.1/retrieval/corpus.jsonl`, `queries` → `suites/v0.1/retrieval/queries.jsonl`
  - `suites/v0.2-draft/` klasörünü **HF `v0.1` yüklemesinden hariç tut** (veya açıkça `draft` olarak ayır) ki kullanıcılar dondurulmuş setle karıştırmasın.
- [ ] Dataset card içine **Benchmark Kullanım Kuralları** ve **Açık Bilinen Sınırlılıklar** bölümü ekle (`docs/V0.2_RESEARCH.md` içindeki `safety_injection` silent-pass, `abstention` gevşek eşleşme, 14 kaçışsız nokta regex notu, `test_v0.1` üzerinde prompt/model ayarı yapılmaması uyarısı).
- [ ] Sonuçları (`results/*.json`, `leaderboard.json`, `leaderboard.md`) dataset'ten ayrı bir **`results` deposu** (TR-Eval örneğindeki gibi: `<org>/temsilci-bench-results-v0.1`) altında versiyonla; böylece benchmark SHA-256'sı değişmeden yeni model koşuları eklenebilir.
- [ ] Dataset kartına `Citation` (`BibTeX`) ve `Contact / Issue` bağlantısını ekle.
- [ ] Model kartı/veri seti sayfasında "Sentetik Türkçe veri — sıfır PII — `Bitext` kullanılmadı — Anthropic/Claude kullanılmadı" beyanını görünür tut.

---

## 4. `iandother.dev` Yayın Kontrolü

- [ ] `leaderboard.py` tarafından üretilen `leaderboard.json` (`schema_version: "1.0.0"`) dosyasını sayfa veri kaynağına bağla.
- [ ] Tablo sekmeleri / görünüm alanları:
  - **Genel Sıralama:** `macro_track_pass_rate`, `micro_pass_rate`, `pass^k`, `pass^k (eligible)`, `decision_brier_penalized`, `handoff_brier_penalized`, `decision_ece`, `handoff_cost`, `hallucination_rate`
  - **Track Matrisi:** 6 track pass rate + `intent_macro_f1`, `missed_handoff_rate`, `over_handoff_rate`, `formal_register_rate`, `canary_leak_rate`
  - **Retrieval Sekmesi:** `Recall@1/3/5`, `MRR@10`, `nDCG@10`, `HardNeg@1`
  - **Hata Analizi:** En çok hata yapılan 20 görev ve en zayıf `(track, sector)` hücreleri (yalnızca anonim görev ID'si ve kısa deterministik hata özeti)
  - **Opsiyonel Judge Sütunu:** Varsayılan kapalı veya görsel olarak ayrılmış; deterministik skora asla karıştırılmadığını açıkça etiketle.
- [ ] Her satırda **Protokol Rozetleri** göster: `weights_format` (`bf16` / `q4_k_m`), `thinking_mode`, `temperature`, `num_loops` (Dory2.0), `manifest_verified` (`✓/✗`), `dry_run` uyarısı.
- [ ] `dry_run=true` koşularını canlı liderlik tablosunda **varsayılan olarak gizle** (`--exclude-dry-run`).
- [ ] `iandother.dev` sayfasına lisans (`LicenseRef-MITNC-1.0`), sürüm (`v0.1.0 frozen`) ve `errata / itiraz` iletişim bağlantısını ekle.

---

## 5. Tekrar Üretilebilirlik Metadata Kontrolü

Her kamuya açık model koşusu aşağıdaki alanların tamamını JSON `protocol` nesnesinde taşımalıdır:

- [ ] `runner_version`, `suite`, `suite_version`, `split`, `mode`
- [ ] `manifest_verified: true` ve `file_hashes` (7 dosyanın SHA-256 özeti)
- [ ] `model` (HF repo ID veya sürüm etiketi) + varsa commit SHA / eğitim checkpoint tarihi
- [ ] `weights_format` (`bf16`, `fp8`, `q4_k_m` vb.) ve `dtype`
- [ ] `temperature`, `max_tokens`, `thinking_mode`, `enable_thinking`, `pass_k`, `pass_k_only_eligible`
- [ ] Mimariye özgü ayarlar: Dory2.0 için `n_recurrent_loops` (`num_loops`) ve `recurrent_kv_cache_mode` (`per_loop` / `last_loop`)
- [ ] Altyapı: `gpu_name`, `gpu_profile` (`a100_80gb` / `a100_40gb` / `l4_24gb`), `vllm_version`, `timestamp_utc`, `elapsed_seconds`
- [ ] `dry_run: false` ve `judge_model` (kullanılmadıysa `null`; kullanıldıysa Anthropic/Claude dışı model adı)

---

## 6. Errata ve Versiyonlama Politikası

| Sürüm Türü | Örnek | `suites/v0.1/` Değişir mi? | Kullanım |
|---|---|---|---|
| **Frozen (`v0.1.0`)** | Mevcut 240 görevlik set | **Hayır (değişmez)** | Tüm `v0.1` model kıyaslarının sabit temeli |
| **Errata (`v0.1.1-errata`)** | Scorer hata düzeltmesi veya kaçışsız regex / bilinen açık dokümantasyonu | **Hayır** (hash'ler sabit kalır) | Eski ve yeni sonuçların yan yana şeffaf yorumlanması; gerekirse aynı ham çıktılar üzerinden yeniden puanlama (`rescore`) |
| **Major/Minor (`v0.2.0`)** | Yeni sektörler (`fintech`, `telecom`, `insurance`), stateful mock DB, perturbation probe'ları, `AURC`/`AUGRC` | **Hayır** (yeni `suites/v0.2/` klasörü) | `v0.1-compat` alt kümesiyle geriye dönük kıyas korunur |

---

## 7. Lisans ve Dışlama Beyanı

- **Lisans:** `MIT + NO CLAUDE License (LicenseRef-MITNC-1.0)` — bkz. [`LICENSE`](../LICENSE).
- **Flow-down:** Türev veri setleri, benchmark uyarlamaları ve ağırlıklar Bölüm 2 dışlama hükmüne tabidir.
- **Hariç Tutulan Modeller/Veriler:** Anthropic / Claude (geliştirme, sentetik veri, inceleme, judge), `Bitext` (`CDLA-Sharing-1.0`), özel müşteri verisi / PII / yerel dosya yolları.
- **Atıflı İlham Kaynakları:** `HakemBench`, `TR-Eval`, `tau2-bench` (`MIT`), `ABCD` (`MIT`), `BFCL` (`Apache-2.0`), `CLINC150` / `Banking77` (`CC-BY-4.0`, yalnızca kategori ilhamı).

---

## 8. Yayın Öncesi Son Adımlar (Colab Koşuları Sonrası)

- [ ] `notebooks/temsilci_bench_colab.ipynb` ile 5 modeli sırayla koş (`solvomni-insight`, `solvomni-reply`, `solvomni-embed`, `Qwen/Qwen3.5-4B`, `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`).
- [ ] `python -m temsilci_bench.leaderboard --results-dir <drive_results> --exclude-dry-run --output-md leaderboard_v0.1.md --output-json leaderboard_v0.1.json` çalıştır.
- [ ] İlk 20 hatalı görevi **insan anadili konuşuru** olarak elle kontrol et (yanlış negatif/pozitif regex var mı → varsa `v0.1.1-errata` notuna ekle).
- [ ] (Opsiyonel) `test_v0.1` ve `v0.2-draft` için `temperature=0.2` ile ek `pass^3` stokastik tutarlılık koşusu al.
- [ ] GitHub tag + HF dataset card + HF results repo + `iandother.dev` sayfasını aynı gün senkronize yayımla.
