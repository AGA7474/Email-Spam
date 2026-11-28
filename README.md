# Email Spam Classifier — Ahmed Gamal

A spam filter built on classic NLP: count the words, feed the counts to Multinomial Naive Bayes, and serve the result in a Streamlit app. Trained on 83,448 labelled emails and evaluated on a 25% holdout at **97.4% accuracy**.

- Portfolio: https://aga7474.github.io/
- LinkedIn: https://www.linkedin.com/in/ahmed-swe

## Results

Measured on the 25% test split (9,881 non-spam, 10,981 spam):

| Metric | Value |
| --- | --- |
| Accuracy | 97.37% |
| Precision (spam) | 98.44% |
| Recall (spam) | 96.54% |
| F1 (spam) | 97.48% |
| Specificity | 98.30% |

```
Confusion Matrix:
[[ 9713   168]
 [  380 10601]]
```

168 non-spam emails were flagged as spam, and 380 spam emails were missed. For a spam filter the false positives matter more than the misses, which is the first thing I would tune.

## Data

Trained on the Spam Email Classification Dataset by Puru Singhvi on Kaggle (https://www.kaggle.com/datasets/purusinghvi/email-spam-classification-dataset), listed there as MIT. It combines the 2007 TREC Public Spam Corpus and the Enron-Spam dataset, which have their own terms. The CSV is not included in this repo. The MIT licence of this repo covers my code only, not the dataset.

## How it works

1. **Data**: `Spam Email Classifier.csv`, two columns, `text` and `label` (`1` = spam, `0` = not spam), 83,448 rows with no missing values in the final frame.
2. **Split**: `train_test_split(..., test_size=0.25)`.
3. **Features**: `CountVectorizer` fitted on the training text only, then used to transform the test text.
4. **Model**: `MultinomialNB`, which suits raw word counts.
5. **Saved artefacts**: `count_vect` (the fitted vectorizer) and `email_class.pkl` (the model), both pickled and committed here.
6. **App**: `app.py`, a four-page Streamlit app - home, classify an email, visualise the dataset (word clouds for spam and non-spam, label distribution), about.

## Files

```
Email Spam Classifier.ipynb   the notebook: exploration, preprocessing practice, training, evaluation
app.py                        Streamlit app
email_class.pkl               trained MultinomialNB model
count_vect                    fitted CountVectorizer
requirements.txt              environment freeze
```

## How to run

Requirements: Python 3.9+ and the packages in `requirements.txt`.

```bash
git clone https://github.com/AGA7474/Email-Spam.git
cd Email-Spam
pip install -r requirements.txt
streamlit run app.py
```

**One edit is required first.** `app.py` loads the model from absolute paths on my old machine:

```python
model = pickle.load(open('E:/Project/email_class.pkl', 'rb'))
vectorizer = pickle.load(open('E:/Project/count_vect', 'rb'))
```

Change those two lines to the file names in this folder (`email_class.pkl`, `count_vect`) and the app runs.

## Known limitations

- The training CSV is not committed, so the "Data Visualization" page needs `Spam Email Classifier.csv` in the same folder; the classification page works without it.
- The pickled model is tied to the scikit-learn version it was trained with. If loading fails, retrain from the notebook (it takes seconds on this dataset).
- `requirements.txt` is a full environment freeze rather than a minimal list.
- No text preprocessing (lowercasing, header stripping, stop words) and no cross-validation: one split, one number.
