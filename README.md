# kd-musi-sentiment

Code for the paper **"Evaluating IndoBERT-to-BiLSTM Knowledge Distillation for Musi Sentiment Analysis"** (submitted to the *Journal of Applied Informatics and Computing*).

The study distills a fine-tuned IndoBERT teacher into a BiLSTM student for binary sentiment classification in Musi (Palembang), a low-resource Indonesian regional language, using only 250 labeled training sentences. It compares distillation with out-of-fold soft labels, an out-of-domain transfer set, class weighting, and TF-IDF + logistic regression baselines.

## Contents

| File | Description |
|---|---|
| `kd_musi_sentiment.ipynb` | Full pipeline, organized by the sections of the paper (2.1–2.6) |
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

Outputs (logits, result tables) are saved to `OUT` (Google Drive by default). Each stage skips itself when its output file already exists, so the notebook can be resumed after a disconnect. Use an empty `OUT` folder for a full reproduction.

The teacher stages (5 full fine-tuning runs and 25 out-of-fold runs) take most of the time. The student and baseline stages run in minutes.

## Pipeline

| Notebook section | Paper section | Output |
|---|---|---|
| 1. Data acquisition | 2.1 | Table 1 |
| 2. Preprocessing | 2.2 | `transfer_mui.csv`, `emb_v2.npy` |
| 3. Teacher fine-tuning | 2.3 | `hasil_teacher.csv` |
| 4. Out-of-fold soft labels | 2.4 | `oof_logits_train_s*.npy`, `transfer_logits_s*.npy` |
| 5. Student and baselines | 2.5 | `t_grid.csv`, `hasil_final.csv` |
| 6. Evaluation | 2.6, 3 | `table3.csv` to `table6.csv` |

## Experimental conditions

| Code | Description |
|---|---|
| T | IndoBERT teacher (`indobenchmark/indobert-base-p1`) |
| B0 / B0-b | TF-IDF (unigram + bigram) + logistic regression, without / with balanced class weights |
| S0 | BiLSTM without distillation |
| S1 | BiLSTM + distillation from out-of-fold teacher logits (α = 0.5, T = 1) |
| S2 | S1 + full transfer set |
| S2b | S1 + class-balanced filtered transfer set |
| S0w / S1w | S0 / S1 with class-weighted cross-entropy |

All neural conditions are run with seeds 42–46.

## Reproducibility note

cuDNN is set to deterministic mode, so repeated runs on the same Colab GPU setup give identical student results. Scores can still differ on other hardware or library versions. CPU latency depends on the machine Colab assigns, so latency ratios vary between sessions; parameter counts and model sizes do not.

## Citation

Citation details will be added after publication.
