# kd-musi-sentiment

Code for the paper **"Evaluating IndoBERT-to-BiLSTM Knowledge Distillation for Musi Sentiment Analysis"** (submitted to the *Journal of Applied Informatics and Computing*).

The study distills a fine-tuned IndoBERT teacher into a BiLSTM student for binary sentiment classification in Musi (Palembang), a low-resource Indonesian regional language, using only 250 labeled training sentences. It evaluates distillation with out-of-fold soft labels, an out-of-domain transfer set, class weighting, and TF-IDF + logistic regression baselines, and examines why distillation does not help in this setting.

## Main results

Test macro-F1, mean ± standard deviation over ten seeds. B0 and B0-b are deterministic.

| Code | Description | Test macro-F1 |
|---|---|---|
| T | IndoBERT teacher (`indobenchmark/indobert-base-p1`) | 0.759 ± 0.030 |
| B0 | TF-IDF (unigram + bigram) + logistic regression | 0.452 |
| B0-b | B0 with balanced class weights | 0.730 |
| S0 | BiLSTM without distillation | 0.705 ± 0.034 |
| S1 | BiLSTM + distillation from out-of-fold teacher logits (α = 0.5, T = 1) | 0.694 ± 0.021 |
| S2 | S1 + full transfer set | 0.664 ± 0.031 |
| S2b | S1 + class-balanced filtered transfer set | 0.698 ± 0.030 |
| S0w | S0 with class-weighted cross-entropy | 0.698 ± 0.014 |
| S1w | S1 with class-weighted cross-entropy | 0.714 ± 0.014 |

No difference between the student conditions compared in the paper is significant after Bonferroni correction.

## Contents

| File | Description |
|---|---|
| `kd_musi_sentiment.ipynb` | Full pipeline, organized by the sections of the paper, plus the additional analyses of the revised version |
| `requirements.txt` | Python dependencies |

## Data

All data are downloaded automatically by the notebook:

- **Labeled data:** Musi (`mui`) sentiment subset of NusaTranslation, part of [NusaWrites](https://github.com/IndoNLP/nusa-writes) (official train/valid/test split: 250/91/500).
- **Unlabeled transfer set:** Musi paragraphs from NusaParagraph (emotion task), also from NusaWrites, split into 5,458 sentences.
- **Word vectors:** Indonesian fastText vectors (`cc.id.300.vec.gz`, about 1.2 GB) from [fasttext.cc](https://fasttext.cc).

No data are stored in this repository. See the NusaWrites and fastText pages for their licenses.

## How to run

1. Open `kd_musi_sentiment.ipynb` in Google Colab.
2. Select a GPU runtime (Runtime → Change runtime type → T4 GPU).
3. Run all cells from top to bottom.

Outputs (logits, result tables) are saved to `OUT` (Google Drive by default). Training stages are skipped when their output files already exist, so the notebook can be resumed after a disconnect. Use an empty `OUT` folder for a full reproduction.

The teacher stages (10 full fine-tuning runs and 50 out-of-fold runs) take most of the time. The student and baseline stages run in minutes.

## Pipeline

| Notebook section | Paper section | Output |
|---|---|---|
| 1. Data acquisition | 2.1 | Table 1 |
| 2. Preprocessing | 2.2 | `transfer_mui.csv`, `emb_v2.npy` |
| 3. Teacher fine-tuning | 2.3 | `hasil_teacher.csv` |
| 4. Out-of-fold soft labels | 2.4 | `oof_logits_train_s*.npy`, `transfer_logits_s*.npy` |
| 5. Student and baselines | 2.5 | `t_grid.csv`, `hasil_final.csv` |
| 6. Evaluation (initial five seeds) | 2.6 | `table3.csv` to `table6.csv` |
| 7. Additional analyses (cells R1–R6, ten seeds) | 3.1–3.6 | See below |

Sections 3–6 use the initial five seeds (42–46). Section 7 adds seeds 47–51 and produces the final values in the paper. The file names in Section 6 follow the table numbers of the first version of the paper.

| Final output | Cell | Paper |
|---|---|---|
| `table_r6_oof.csv` | R6 | Section 3.1 (soft-label quality) |
| `table3_10seeds.csv` | R5 | Table 4 |
| `table4_10seeds.csv` | R5 | Table 5 |
| `figure2_10seeds.png` | R6 | Figure 2 |
| `table_r3_transfer.csv` | R3 | Section 3.4 (corpus comparison) |
| `table5_10seeds.csv` | R6 | Table 6 |
| `table_r1_efficiency.csv` | R1, R1b | Table 7 (BiLSTM and B0-b) |
| `hasil_teacher_10seeds.csv`, `hasil_final_10seeds.csv` | R4 | Results per seed |

## Reproducibility note

All neural conditions are run with ten seeds (42–51) on an NVIDIA Tesla T4 GPU. cuDNN is set to deterministic mode, so repeated runs on the same Colab GPU setup give identical student results. Scores can still differ on other hardware or library versions. CPU latency and training time depend on the machine Colab assigns and vary between runs; parameter counts and model sizes do not.

## Citation

Citation details will be added after publication.
