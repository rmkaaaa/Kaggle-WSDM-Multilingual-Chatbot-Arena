# Multilingual Chatbot Arena · WSDM Cup

[Competition](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena) · Which of two replies did the user prefer?

A CPU baseline using reply structure and overlap with the prompt. Model identities and language labels are unavailable at inference and excluded from training.

## Validation

The 48,439 pairs split into 38,775 training and 9,664 validation rows. Identical prompts after trimming and case folding stay together. Reversing a pair negates the features and reverses the label. Training includes both orders and inference averages complementary probabilities. Exact ties go to B.

The three public test rows check the file format only. All reported figures come from one local split used to compare candidates.

## Results

| Model | Accuracy | Log loss |
|---|---:|---:|
| Training prior | 50.97% | 0.6930 |
| Longer reply (60% confidence) | 58.28% | 0.6800 |
| Length regression | 58.28% | 0.6806 |
| All features, linear | 59.92% | 0.6623 |
| Gradient boosting | **61.05%** | **0.6539** |
| Equal blend | 60.98% | 0.6560 |

Boosting won by just seven correct decisions over the blend. The [language breakdown](languages.csv) describes the blend on the twelve largest groups. Whitespace-based features behave differently across scripts, and surface features cannot establish factual correctness. [Exact scores](scores.csv).

**Итог.** Бустинг улучшил точность на 2,77 процентного пункта относительно выбора более длинного ответа. Разрыв со смесью моделей мал, устойчивость преимущества на других разбиениях не проверялась.

## Reproduce

Place train.parquet, test.parquet, sample_submission.csv under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
