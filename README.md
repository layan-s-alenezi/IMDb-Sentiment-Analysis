# Movie Reviews Sentiment Analysis

An academic group project developed for Natural Language Processing (CS463) at Majmaah University. The project classifies IMDb movie reviews as positive or negative and compares traditional machine learning with a neural network.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/layan-s-alenezi/IMDb-Sentiment-Analysis/blob/main/NLP_Project_Final_Colab%202.ipynb)

## Dataset

- 50,000 balanced IMDb reviews (25,000 per class)
- Stratified 80/20 train-test split
- [Dataset on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

## Methodology

1. Load and inspect the dataset.
2. Clean text, remove HTML and stop words while retaining negation words, and apply Porter stemming.
3. Extract 5,000 features using Bag of Words and TF-IDF.
4. Train Multinomial Naive Bayes, Logistic Regression and a feedforward neural network.
5. Evaluate accuracy, precision, recall and F1-score.

## Reported Results

| Model | Features | Accuracy | Precision | Recall | F1-score |
|---|---|---:|---:|---:|---:|
| Naive Bayes | BoW | 84.43% | 84.76% | 83.96% | 84.36% |
| Naive Bayes | TF-IDF | 84.88% | 84.32% | 85.70% | 85.00% |
| Logistic Regression | BoW | 87.03% | 86.95% | 87.14% | 87.04% |
| **Logistic Regression** | **TF-IDF** | **88.78%** | **88.20%** | **89.54%** | **88.86%** |
| Neural Network | TF-IDF | 87.54% | 87.90% | 87.06% | 87.48% |

Logistic Regression with TF-IDF achieved the highest reported accuracy. Neural network experiments compared 10, 15, 20 and 30 epochs; 10 epochs were selected using validation accuracy. Longer training showed signs of overfitting.

### Model Accuracy Comparison

![Model accuracy comparison](results/model-comparison.svg)

## Technologies

Python, pandas, NLTK, scikit-learn, TensorFlow/Keras, Matplotlib, KaggleHub and Google Colab.

## Reproducibility

The results above are from the submitted academic report. The [project notebook](NLP_Project_Final_Colab%202.ipynb) is included. The Colab link requires repository access while the repository is private. To reproduce the results, open the notebook in Colab and run the cells in order. Neural network results may vary across environments.

## Contributor

**Layan Sultan Al-Enezi**
