# NLP Pipeline and News Classification

A complete NLP pipeline with a 4-class news classifier (World, Sports, Business, Sci/Tech).

## Features
- Preprocessing: lowercasing, regex, punctuation and stop-word removal, tokenization, lemmatization
- Bag of Words and TF-IDF
- POS tagging and Named Entity Recognition (spaCy)
- Comparison of Naive Bayes, Logistic Regression and Linear SVM
- Streamlit web app

## Run
```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python tasks_1_to_3.py
python train.py
python predict.py
streamlit run app.py
```

## Results
Trained on 30,000 AG News articles, tested on 7,600.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 0.900 | 0.899 |
| Logistic Regression (deployed) | 0.905 | 0.905 |
| Linear SVM | 0.908 | 0.908 |

![Confusion matrix](confusion_matrix.png)

## Dataset
AG News, downloaded from [CharCnn_Keras](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv).
