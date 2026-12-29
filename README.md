# AI-Generated Text Detection

Is a text written by a person or by an AI? This project compares classical machine learning with fine-tuned BERT and DistilBERT, then combines the two into an ensemble.

NLP course project at AIUB, made by a team of 4.



https://github.com/user-attachments/assets/58f993ee-1cc6-493f-9492-90633914c76e



## Results

All three models were tested on the same 14,912 texts from Dataset 1, after duplicates were removed.

| Model | Test accuracy | Wrong answers |
| --- | --- | --- |
| BERT | 99.02% | 146 |
| DistilBERT | 99.05% | 141 |
| **Ensemble (BERT + DistilBERT)** | **99.37%** | **94** |

The ensemble averages the probabilities of both models (soft voting). It makes about a third fewer mistakes than either model alone.

> The BERT and DistilBERT scores used a separate validation set to choose the best epoch. The saved ensemble run chose its epoch on the test set, so 99.37% may be slightly optimistic. [07_ensemble.ipynb](notebooks/07_ensemble.ipynb) has the corrected setup, which has not been run yet.

![BERT training curves](docs/bert-training.png)

<details>
<summary>DistilBERT training curves</summary>

![DistilBERT training curves](docs/distilbert-training.png)
</details>

## What we learned

**1. A perfect score can be a warning.** Almost every model got 100% on Dataset 2. The reason was in the data: all 10,004 AI texts contain the words "AI-generated", and none of the 9,996 human texts do. The models only had to find that label, so the Dataset 2 scores say nothing about real detection.

**2. Simple models are strong here.** A linear SVM with TF-IDF reached 99.19%, about the same as BERT.

**3. Smaller was better.** DistilBERT beat BERT in the best settings, with about 40% fewer parameters.

## Grid search

We tried 8 settings for each model on Dataset 1. This was an earlier stage: 17,210 test texts, before duplicates were removed, with the epoch chosen on the test set. Compare these numbers with each other, not with the table above.

| Learning rate | Batch size | Weight decay | BERT | DistilBERT |
| --- | --- | --- | --- | --- |
| 2e-5 | 16 | 0.01 | 98.99% | 99.16% |
| 3e-5 | 16 | 0.01 | 99.01% | 99.24% |
| 2e-5 | 32 | 0.01 | 99.05% | 98.80% |
| 3e-5 | 32 | 0.01 | 99.08% | 99.20% |
| 2e-5 | 16 | 0.1 | **99.09%** | **99.25%** |
| 3e-5 | 16 | 0.1 | **99.09%** | 99.21% |
| 2e-5 | 32 | 0.1 | 99.07% | 99.13% |
| 3e-5 | 32 | 0.1 | 98.97% | 98.96% |

The final DistilBERT run and the ensemble use 2e-5 / 16 / 0.01, because the ensemble was built before the grid was finished.

<details>
<summary>Classical models on Dataset 1 (17,211 test texts, duplicates included)</summary>

| Model | Bag of Words | TF-IDF |
| --- | --- | --- |
| Naive Bayes | 94% | 95% |
| Logistic Regression | 99% | 98% |
| Linear SVM | 99% | 99% |
</details>

## Data

| | Dataset 1 | Dataset 2 |
| --- | --- | --- |
| Kaggle name | AI Text Detection Dataset | Global AI vs Human Content Dataset 2026 |
| Rows | 86,053 | 20,000 |
| After removing duplicates | 74,556 | 8,242 |

The final models use a 70 / 10 / 20 split for training, validation and test, with seed 42. The data is not included here because of its size.

## How it works

```
Raw text -> lowercase -> remove links and punctuation -> remove stop words
         -> lemmatize -> remove duplicates -> split 70 / 10 / 20
         -> BERT       --+
                         +--> average the probabilities -> human or AI
         -> DistilBERT --+
```

Fine-tuning uses up to 5 epochs with early stopping and reads the first 128 tokens of each text.

## Run it

1. Download both datasets from Kaggle and save them as `dataset/data1.csv` and `dataset/data2.csv`, next to the notebooks.
2. Install the packages:

   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. Run the notebooks in this order:

| Notebook | What it does |
| --- | --- |
| `01_preprocessing` | Cleans the text |
| `02_remove_duplicates` | Makes `data1_clean.csv` and `data2_clean.csv` |
| `03`, `04` | Classical models on each dataset |
| `05_bert` | Fine-tunes BERT |
| `06_distilbert` | Fine-tunes DistilBERT |
| `07_ensemble` | Combines both models |
| `grid_search_*` | My part of the grid search (2 of the 8 settings) |

Notebooks 05 to 07 need a GPU. We used Kaggle: upload the two clean files there and change `DATA_DIR` to your dataset folder.

## Limits

- Only one split and one seed, so differences of a few texts may be chance.
- The models see only the start of long texts.
- Not tested on newer AI models, other topics or rewritten text. Do not use it to accuse someone of using AI.

## My part

I ran the 2e-5 / 32 / 0.01 and 3e-5 / 32 / 0.01 settings for BERT and DistilBERT on both datasets, and wrote the report sections on choosing the best BERT and DistilBERT models.

**Md. Rashedul Islam Shadhin** · [Portfolio](https://rashedswadhin.de5.net)
