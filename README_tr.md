# Code-Mixed Prompts — doğrulama paketi (revizyon)

Bu paket, "The Effect of Turkish-English Code-Mixed Prompts on the Code Generation Performance of Large Language Models" makalesindeki sayıları problem bazındaki ham sonuçlardan yeniden üretmek için gerekenleri içerir.

## Deneyin çalıştırmaları

| Çalıştırma | Defter | Veri | Modeller | Makalede |
|---|---|---|---|---|
| 1. İlk sürüm | `code/CodeMix_TR_EN_Deney_v2.ipynb` | `prompts/codemix_v3.json.gz` (MBPP istemlerinde üç `assert` satırı görünür) | 8 model | HumanEval sonuçları; MBPP sonuçları yalnızca karşılaştırma (Bölüm IV-A) |
| 2. Ek modeller | `code/CodeMix_yeni_modeller.ipynb` | `prompts/codemix_v3.json.gz` | Gemma-4-E4B, Turkish-Llama-8B | HumanEval sonuçları; MBPP sonuçları yalnızca karşılaştırma |
| 3. Revizyon | `code/CodeMix_revizyon.ipynb` | `prompts/codemix_v5_revizyon.json.gz` (MBPP istemlerinde testler yok, yerine fonksiyon imzası) | 10 model | Bütün MBPP sonuçları |
| 4. Gemma 2048 token ve rastgele sıra | `code/CodeMix_gemma2048_random_order.ipynb` | `prompts/codemix_v6_random_orders.json.gz` (v5 + iki yeni rastgele sıra) | Gemma-4-E4B (2.048 token); rastgele sıra için 7 model | Duyarlılık analizleri (Bölüm IV-A ve IV-C); sonuçlar `results/gemma2048_random_order_long.csv`, ortam ve model sürümleri `results/run4_config.json` (çalıştırma sırasında veri dosyasının adı `codemix_v6_ek.json.gz` idi; içerik aynı) |
| 5–6. Temel modeller | `code/CodeMix_base_models.ipynb` | `prompts/codemix_v6_random_orders.json.gz` (ana deney + kontroller) | Bilge-9B-base, Qwen3-8B-Base (tamamlama biçimi, sohbet şablonu yok) | Bölüm IV-G, Tablo IX; çalıştırma 5 `REP_PENALTY = 1.0` (raporlanan), çalıştırma 6 `REP_PENALTY = 1.1` (duyarlılık); sonuçlar `results/base_models/`, analiz `code/base_models.py` |
| 7. Kontroller (EN-PARA, EN-BT, TR-PARA) | `code/CodeMix_controls.ipynb` | `prompts/control_prompts.csv` (defterde gömülü) + EN ve TR istemleri | 10 model | Tablo IV–V, Bölüm IV-B ve IV-D; sonuçlar `results/controls/`, analiz `code/gap_decomposition.py`, `code/tr_para.py` |

Üç çalıştırmada da ayarlar aynıdır: aynı sistem mesajı, sıcaklık 0, 768 yeni token, aynı kod çıkarma ve testler. Kontrol istemlerinin makalede kullanılan sonuçları çalıştırma 7'den gelir. HumanEval istemleri üç çalıştırmada aynıdır.
MBPP'de değişen tek şey: istemdeki üç `assert` satırının yerine referans çözümün fonksiyon imzası verildi (ör. `def remove_Occ(s, ch):`). Puanlama aynı üç testle yapılır, ama testler artık modele gösterilmez.

Turkish-Llama-8B'nin (`ytu-ce-cosmos/Turkish-Llama-8b-Instruct-v0.1`) yapılandırmasında Llama-3 sohbet şablonunun tur sonu işareti `<|eot_id|>` durdurma işareti olarak tanımlı değildir. Defterler bu işareti sözlükte varsa ayrıca durdurma işareti yapar (modelin kendi sayfasındaki örnek kod da böyle yapar).

## İçerik

| Klasör / dosya | Açıklama |
|---|---|
| `results/all_results_long.csv` | Makalenin ham sonuçları, 75.178 satır: HumanEval (çalıştırma 1 ve 2) + MBPP (çalıştırma 3). Her satır bir model, sistem mesajı dili (`sys`), deney kümesi (`set`) ve istem için tek bir sonuçtur. |
| `results/mbpp_with_asserts_long.csv` | Karşılaştırma: MBPP'nin testler istemde görünürken alınan sonuçları (çalıştırma 1 ve 2), 45.926 satır, aynı sütunlar. |
| `results/subset235_table.csv` | Tablo VI: dört aralığın hepsinde sürümü olan 235 problemde on modelin pass@1 değerleri. |
| `results/subset235_problem_level.csv` | Aynı 235 problem için model × problem düzeyinde 1/0 sonuçlar. |
| `results/mbppplus_rescored_long.csv` | MBPP+ ile yeniden puanlama (testsiz MBPP, on model): MBPP+'ta da bulunan 221 problemin cevapları orijinal testlerle (`passed`) ve MBPP+ testleriyle (`base`, `plus`). |
| `results/mbppplus_rescored_with_asserts_long.csv` | Aynı yeniden puanlama, testler istemde görünürken (çalıştırma 1, sekiz model). |
| `results/generations/` | Modellerin ürettiği cevaplar. `original_8_models/`: çalıştırma 1 (ana deney istemleri, İngilizce sistem mesajı; Qwen2.5-3B ve 7B için Türkçe sistem mesajı da). `new_models/`: çalıştırma 2. `mbpp_no_asserts/`: çalıştırma 3. Her satırda `key`, `output` (modelin cevabı) ve token sayıları vardır. `key`, çalıştırma 1 ve 2'de istem metninin SHA-1 özetinin ilk 16 karakteridir; çalıştırma 3'te `görev + "\x1f" + istem` metninin özetidir (testler gizlenince MBPP 76 ve 347'nin istemleri aynı olduğu için). `base_models/`: çalıştırma 5–6. `controls/`: çalıştırma 7 (kontroller). Çalıştırma 1–6 dosyalarında kontrol istemlerinin önceki sürümüne verilen cevaplar da bulunur; bunlar kullanılmaz. |
| `prompts/codemix_v5_revizyon.json.gz` | Çalıştırma 3'ün verisi: 664 problemin testleri, referans çözümleri ve bütün istemler (HumanEval v3 ile aynı, MBPP testsiz). |
| `prompts/codemix_v3.json.gz` | Çalıştırma 1 ve 2'nin verisi. |
| `prompts/prompts_all.csv` | Bütün istemler CMI değerleriyle (çalıştırma 3). `prompts_all_with_asserts.csv`: aynı istemlerin testli MBPP sürümü. |
| `prompts/translations.csv` | 664 problemin İngilizce açıklaması, Türkçe çevirisi ve tamamen karışık sürümü. |
| `prompts/translations_annotated/` | Terim işaretli çeviriler: `{Türkçe kelime|İngilizce kök+ek}`. 664 problemde 3.283 işaret, 320 farklı terim. |
| `prompts/control_prompts.csv` | Kontrol istemleri (EN-PARA, EN-BT, TR-PARA; 664'er). Yardımcı modelle üretildi, kaynağından ayrılan yerlerde elle düzeltildi (`revised_by_hand`); `literals_kept` sayıların ve kod adlarının korunduğunu gösterir. |
| `prompts/terim_sozlugu.csv` | Terim sözlüğü: İngilizce terim, ek uyumu için Türkçe okunuşu ve grubu (`tier`). |
| `code/` | Defterler ve makaledeki tablo, şekil ve sayıları üreten betikler (aşağıda). |
| `tables/` | `all_results_long.csv` üzerinden revizyon defterinin analiz hücreleriyle üretilen tablolar. |

## Terminoloji: `tier`

- `tier = 1`: makaledeki 32 temel programlama terimi (function, list, string, array gibi).
- `tier = 2`: diğer teknik terimler (288 terim).
- `order == "tier"`: standart geçiş sırası (önce temel terimler, her grup içinde metindeki sıra). `order == "random"`: rastgele geçiş sırası.

Sözlükte 367 satır vardır; bunların 320'si çevirilerde işaretlidir. Kalan 47 satır hiçbir istemde geçmez ama `term_effects.py` terim eşleştirmesinde sözlüğün tamamını kullandığı için dosyada bırakılmıştır.

## Ham sonuç dosyası (`all_results_long.csv`)

| `sys` | `set` | Modeller | Satır | Makalede |
|---|---|---|---|---|
| en | main | 10 model | 46.110 (10 × 4.611) | Ana deney (Tablo IV, VI, VII, VIII) |
| en | control | 10 model | 13.280 (10 × 664 × 2) | EN-PARA ve EN-BT, çalıştırma 7 (Tablo IV, V) |
| tr | main | Qwen2.5-3B, Qwen2.5-7B | 9.222 | Türkçe sistem mesajı (Bölüm IV-C) |
| en | order | Qwen2.5-3B, Qwen2.5-7B | 5.242 | Rastgele terim sırası (Bölüm IV-C, IV-E) |
| en | noapos | Qwen2.5-3B, Qwen2.5-7B | 1.324 | Kesme işaretsiz yazım (Bölüm IV-C, IV-F) |

Sütunlar: `passed` 1/0, `err` hata türü, `n_task` görev isteminin token sayısı, `n_out` üretilen token sayısı, `truncated` 768 token sınırına ulaşıldı mı, `cond` EN / TR / CM / EN_PARA / EN_BT, `bin` CM satırlarında CMI aralığı (diğerlerinde koşul adı), `k` geçirilen terim sayısı, `K` problemdeki toplam terim sayısı, `ctrl_ok` kontrol istemi otomatik denetimi geçti mi, `m` kısa model adı.

İstem kümeleri: her problem için EN, TR ve K karışık sürüm (toplam 664 + 664 + 3.283 = 4.611 istem). Rastgele sıra: 591 problemde k = 1…K−1 (2.621 istem). Kesme işaretsiz: tamamen karışık sürüm (662 istem; HumanEval 24 ve 53'te teknik terim yoktur).

## Tabloları yeniden üretmek

Gerekli paketler: pandas, numpy, scipy, statsmodels, matplotlib. Betikler herhangi bir klasörden çalışır ve çıktılarını çalıştırıldıkları klasöre yazar.

```
python code/tables_from_results.py results/all_results_long.csv   # Tablo IV–VIII, Bölüm IV-C (seçim etkisi, 235 problem, düzeltilmiş aralıklar, permütasyon testi)
python code/cmi_trend.py                                            # Bölüm IV-C, regresyon (problem içinde CMI etkisi)
python code/recovery_stability.py                                   # Tablo VIII, kararlılık (Bölüm IV-D)
python code/term_effects.py                                         # terim analizi (Bölüm IV-E)
python code/assert_comparison.py                                    # Bölüm IV-A: MBPP testli ve testsiz karşılaştırma
python code/mbppplus_rescore.py                                     # Bölüm IV-A: MBPP+ yeniden puanlama özeti (--with-asserts: ilk sürüm)
python code/fig1_overview.py; python code/fig2_error_types.py; python code/fig3_gap_parts.py; python code/fig4_paired_differences.py   # Şekil 1–4
```

`mbppplus_rescore.py --rescore MbppPlus.jsonl` puanlamayı baştan yapar (`evalplus` paketi ve EvalPlus v0.2.0 MbppPlus.jsonl gerekir). Programlar sırayla çalıştırılır; küçük bir makinede birkaç evalplus denetimi paralel çalıştırıldığında yanlış başarısızlıklar görüldü. Süre sınırına yakın çalışan birkaç program farklı çalıştırmalarda farklı sonuç verebilir.

## Makale – dosya eşleşmesi

| Makale | Kaynak |
|---|---|
| Tablo I | `tables/M1_bin_counts.csv` |
| Tablo II | `prompts/prompts_all.csv` (MBPP 22, HumanEval 26) |
| Tablo III | Çalıştırmalar ve değerlendirme sayıları: `results/run4_config.json`, `results/base_models/run5_config.json`, `results/base_models/run6_config.json` |
| Tablo IV | `tables_from_results.py` (Table IV); model bazında `tables/C1_gap_decomposition.csv` |
| Tablo V, Şekil 3 | `tables_from_results.py` (havuzlanmış satırlar); model bazında `gap_decomposition.py` → `tables/C1_gap_decomposition_long.csv`, `fig3_gap_parts.py` |
| Tablo VI (235 problem) | `results/subset235_table.csv`; eşleştirilmiş farklar `tables/R3_full_ladder_paired.csv`, `tables_from_results.py` |
| Tablo VII, Şekil 4 | `tables_from_results.py` (havuzlanmış), `tables/R2_paired_all.csv` (model bazında), `fig4_paired_differences.py` |
| Tablo VIII | `tables_from_results.py`, `recovery_stability.py` (EN-PARA satırı) |
| Tablo IX, Bölüm IV-G (temel modeller) | `base_models.py`, `results/base_models/` |
| Bölüm III-A, çeviri denetimi (647 problem) | duyarlılık `tables/S1_audit_sensitivity.csv` |
| Bölüm III-B, token sınırına ulaşan cevaplar | `all_results_long.csv` (`truncated`) |
| Bölüm IV-A, model bazında EN–TR farkı ve p-değerleri | `tables/R2_paired_all.csv` (`range == "TR"`) |
| Bölüm IV-A, hata türleri, Şekil 2 | `tables/R6_error_types.csv`, `fig2_error_types.py` |
| Bölüm IV-A, testli/testsiz MBPP ve MBPP+ | `assert_comparison.py`, `mbppplus_rescore.py` |
| Bölüm IV-B, çeviri denetimi duyarlılığı | `tables/S1_audit_sensitivity.csv` |
| Bölüm IV-C, model düzeyinde karşılaştırmalar, eşdeğerlik, güç | `tables/R2_paired_all.csv`, `tables/P1_pooled_paired.csv`, `tables/P3_power.csv` |
| Bölüm IV-C, regresyon | `cmi_trend.py` |
| Bölüm IV-C, sistem mesajı / terim sırası / kesme işareti | `tables/A2_system_prompt_language.csv`, `tables/A3_switch_order.csv`, `tables/A4_apostrophe.csv` |
| Bölüm IV-D | `recovery_stability.py`; TR-PARA karşılaştırması `tr_para.py` |
| Bölüm IV-E | `term_effects.py` |
| Bölüm IV-F, girdi token verimliliği | `tables/R5_token_cost.csv` (kesme işareti `tables/A4_apostrophe.csv`) |
| Tablo X, XI | Tablo IV, VII ve `R5_token_cost.csv` değerlerinden derlendi |

## Notlar

- Bir aralıkta aynı problemin birden fazla sürümü varsa o aralık için en yüksek CMI'lı sürüm kullanılır (eşitlikte daha çok terim geçirilmiş olan).
- Havuzlanmış analizlerde önce her problem için on modelin ortalaması alınır, sonra problemler üzerinden karşılaştırma yapılır.
- Güven aralıkları problemler üzerinden bootstrap ile hesaplanır (2.000 yeniden örnekleme, sabit tohum); betikler arasında son basamakta küçük farklar olabilir.
- Gemma-4-E4B cevaplarının %21,5'i 768 token sınırına ulaşır (model çözümünü uzun kod yorumlarıyla açıklar); bu oran İngilizce ve Türkçe istemlerde benzerdir. Diğer modellerde oran %0,42'dir.
- Defterler Google Colab için yazılmıştır. Çıktılar Drive'daki `CodeMix_TR_EN_sonuclar`, `CodeMix_TR_EN_yeni_modeller` ve `CodeMix_TR_EN_revizyon` klasörlerine yazılır; yol 1. hücrede değiştirilebilir.
