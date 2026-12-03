# Turkish-English Code-Mixed Prompts for Code Generation

Replication package for the paper **"The Effect of Turkish-English Code-Mixed Prompts on the Performance of Large Language Models"** (S. Dedeakayoğulları, Ö. Korkmaz, M. A. Çifçi, Bandırma Onyedi Eylül University).

The 664 problems of MBPP (500) and HumanEval (164) were translated into Turkish, and the technical terms were switched back to English one at a time (3,283 mixed prompts), with Turkish as the matrix language. Ten open-weight models were evaluated with pass@1. This repository contains everything needed to recompute the tables, figures and numbers of the paper from the problem-level results, as well as the notebooks that produced those results.

A Turkish version of this README with more detail is in [`README_tr.md`](README_tr.md).

## Contents

| Path | Content |
|---|---|
| `prompts/codemix_v5_revizyon.json.gz` | Data of the final run: tests, reference solutions and all prompts (HumanEval as in v3; MBPP without the test assertions, with the function signature instead). |
| `prompts/codemix_v3.json.gz` | Data of the first run (MBPP prompts include the three test assertions). |
| `prompts/prompts_all.csv` | All prompts with their CMI values (`prompts_all_with_asserts.csv`: MBPP with visible assertions). |
| `prompts/translations.csv`, `prompts/translations_annotated/` | English descriptions, Turkish translations and the marked terms (`{Turkish word|English stem+suffix}`). |
| `prompts/terim_sozlugu.csv` | Term dictionary: English term, Turkish pronunciation for suffix harmony, group (`tier` 1 = 32 basic terms). |
| `prompts/control_prompts_EN-PARA_EN-BT.csv` | Control prompts (reworded English, back-translated English) and their automatic checks. |
| `results/all_results_long.csv` | Problem-level results of the paper (one row per model, system-message language, prompt set and prompt). |
| `results/mbpp_with_asserts_long.csv` | MBPP results with the assertions visible in the prompt (comparison in Section IV-A). |
| `results/mbppplus_rescored_long.csv` | MBPP+ rescoring of the MBPP answers. |
| `results/generations/` | All model outputs: `original_8_models/` (first run), `new_models/` (Gemma-4-E4B and Turkish-Llama-8B), `mbpp_no_asserts/` (final MBPP run, ten models). |
| `tables/` | Tables produced by the notebook analysis cells. |
| `code/` | Colab notebooks and the scripts listed below. |

## Experiment

Three runs with identical settings (vLLM 0.34.0, temperature 0, 768 new tokens, context length 4,096, seed 0, same system message, same code extraction and tests, 10-second time limit and 4 GB memory limit per program):

1. `code/CodeMix_TR_EN_Deney_v2.ipynb`: first run, eight models. Its HumanEval results are used in the paper.
2. `code/CodeMix_yeni_modeller.ipynb`: Gemma-4-E4B and Turkish-Llama-8B (`ytu-ce-cosmos/Turkish-Llama-8b-Instruct-v0.1`). HumanEval results are used.
3. `code/CodeMix_revizyon.ipynb`: MBPP without the test assertions in the prompt, all ten models. All MBPP results in the paper come from this run.

For Turkish-Llama-8B, `<|eot_id|>` is added as a stop token because its generation configuration lacks it.

## Reproducing the paper

Requirements: Python 3, pandas, numpy, scipy, statsmodels, matplotlib. Scripts can be run from any folder and write their outputs to the current folder.

```
python code/tables_from_results.py results/all_results_long.csv   # Tables III-VII, Section IV-C
python code/cmi_trend.py                                            # Section IV-C, within-problem regression
python code/recovery_stability.py                                   # Table VII, stability (Section IV-D)
python code/term_effects.py                                         # term effects (Section IV-E)
python code/assert_comparison.py                                    # Section IV-A: MBPP with and without assertions
python code/mbppplus_rescore.py                                     # Section IV-A: MBPP+ summary
python code/fig1_overview.py; python code/fig2_error_types.py; python code/fig3_gap_parts.py; python code/fig4_paired_differences.py
```

`python code/mbppplus_rescore.py --rescore MbppPlus.jsonl` repeats the MBPP+ scoring (requires `evalplus` and MbppPlus.jsonl of EvalPlus v0.2.0). The notebooks regenerate all model outputs on Google Colab (L4 or A100 GPU; a Hugging Face token is needed for the Llama models).

## Licenses

- Code (`code/`): MIT License, see [`LICENSE`](LICENSE).
- Data created for this study (translations, mixed prompts, term dictionary, control prompts, results, tables): CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).
- The original problems, tests and reference solutions come from MBPP (CC BY 4.0) and HumanEval (MIT License); please cite the original benchmarks as well. The model outputs were generated with the models listed in the paper and are subject to their licenses.

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the paper if you use this data.
