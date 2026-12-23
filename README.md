# SMS spam checker

A machine learning model that checks if a text message looks like spam, and shows which words changed the score.

**[Open the live demo](https://areebaop24-cloud.github.io/sms-spam-checker/)**

![Screenshot](cover.png)

## Results

| Test | Result |
|---|---|
| 1,035 messages the model had never seen | 98.9% right |
| Spam caught | 124 of 131 |
| Normal messages wrongly marked | 4 of 904 |
| 20 new messages in today's style | 16 of 20 right |

The last row matters most. The training messages are from the 2000s, so the model is weaker on today's messages. For example, it misses "Mom, my phone broke, this is my new number" and marks a bank code as spam.

## How it works

1. Remove repeated messages, so the same one is never in both training and test data.
2. Turn words and word pairs into numbers with TF-IDF.
3. Compare Naive Bayes, Linear SVM and logistic regression with 5-fold cross-validation.
4. Choose logistic regression: it had the best F1 score, and every word has a weight, so the answer can be explained.
5. Save the weights to `model.json`. The web page runs the model in JavaScript, so messages never leave the browser.

## Built with

Python, scikit-learn, pandas, JavaScript, HTML, CSS.

## Run it

```
pip install -r requirements.txt
python train.py
python build_page.py
```

Then open `index.html`. `check_page.py` checks that the page and Python give the same score on all 1,035 test messages.

## Data

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and José María Gómez Hidalgo, CC BY 4.0. The 20 new messages in `data/new_messages.tsv` were written for this project.

## Next steps

Add recent messages, and messages in Urdu and Roman Urdu.
