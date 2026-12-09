# SMS Spam Classification Project

**Project by Khalid**

A comparison of two SMS spam classifiers using a train-only subword vocabulary, a stratified development split, and a held-out test set.

| Split | Model | Spam F1 | Legitimate messages flagged | Spam messages missed |
| --- | --- | ---: | ---: | ---: |
| Development | Multinomial Naive Bayes | **0.955** | 4 | 6 |
| Development | Logistic regression | 0.938 | **0** | 13 |
| Test | Multinomial Naive Bayes | **0.960** | 6 | 3 |

The source project used 5,572 messages, including 747 spam messages. Naive Bayes with raw counts was selected by development-set spam F1. Logistic regression with TF-IDF had fewer development false positives, a relevant trade-off when legitimate messages are costly to block. The models use different feature representations, so this comparison does not isolate the classifier's effect.

## Workflow

1. Split messages into approximately 70% training, 15% development, and 15% test with stratification by label.
2. Learn a 1,000-entry target BPE vocabulary on training text. Compare raw counts, binary indicators, and TF-IDF feature dimensions.
3. Fit the two classifiers, compare development F1, and evaluate the selected configuration once on the held-out test set.

## Run

Use the `SMSSpamCollection` file from the UCI collection as a tab-separated file without a header.

```bash
python -m pip install -r requirements.txt
python classify.py path/to/SMSSpamCollection
```

The [reported metrics](results/reported_metrics.csv) come from the supplied project output. The new code's word-tokenizer path was tested with synthetic messages. The original BPE results were not independently rerun. Source messages and the original PDF are not shipped in this project.

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
