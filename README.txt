# Sentiment Analysis Using DistilBERT and Logistic Regression

This repository contains the implementation of a **multilingual sentiment analysis** project using **DistilBERT** and **Logistic Regression**. The project focuses on analyzing text data in **English and Hindi** to classify sentiments into **positive, neutral, and negative** categories.

## Dataset

The dataset used for this project is the **Multilingual Sentiment and Emotion Analysis Dataset** from Kaggle:

- **Source:** [Kaggle](https://www.kaggle.com/datasets/rhythmghai/multilingual-sentiment-and-emotion-analysis-dataset)  
- **Languages:** English (`en`) and Hindi (`hi`)  
- **Size:** 3,315 samples  
- **Columns:** `text`, `emotion`, `language`

The emotions were mapped into **3 sentiment labels**:

| Sentiment | Label | Original Emotions Mapped |
|-----------|-------|--------------------------|
| Negative  | 0     | sad, angry, frustration, disgust, confusion, fear |
| Neutral   | 1     | neutral, surprise |
| Positive  | 2     | happy, joy, love, trust, anticipation |

## Preprocessing

- Text cleaning: Removed punctuation, special characters, and extra spaces.  
- Converted text to lowercase.  
- Stopwords removed (English + Hindi).  
- Tokenization: `DistilBERT` tokenizer used for deep learning model.  
- TF-IDF vectorization used for Logistic Regression.

## Models

### 1. Logistic Regression
- TF-IDF vectorized features.  
- Trained using `scikit-learn`'s `LogisticRegression`.  
- Maximum iterations: 1000.  

### 2. DistilBERT
- Pretrained `distilbert-base-multilingual-cased` from Hugging Face.  
- Fine-tuned for sentiment classification (3 labels).  
- Training batch size: 16  
- Learning rate: 5e-5  
- Epochs: 2  

## Results

| Model               | Accuracy | Precision | Recall | F1-Score |
|--------------------|----------|----------|--------|----------|
| Logistic Regression | 0.99     | 0.99     | 0.99   | 0.99     |
| DistilBERT          | 1.00     | 1.00     | 1.00   | 1.00     |

- DistilBERT outperformed Logistic Regression, especially in correctly classifying subtle sentiments in multilingual text.  
- Training time was relatively fast due to the small dataset and use of GPU (Intel Iris Xe).

### Visualizations
- Confusion matrices for both models.  
- Accuracy comparison bar chart.  
- Training loss curve for DistilBERT.  

## Limitations
- Small dataset (3,315 samples).  
- Only English and Hindi supported.  
- Potential class imbalance in some sentiment categories.  

## Future Work
- Expand dataset size and include more languages.  
- Experiment with other transformer models like BERT, RoBERTa, or XLM-R.  
- Explore data augmentation and class balancing techniques.  

## Code
The entire code for data preprocessing, model training, evaluation, and visualization is in this repository.

## References
1. R. Ghai, “Multilingual Sentiment and Emotion Analysis Dataset,” Kaggle, 2022. [Online]. Available: https://www.kaggle.com/datasets/rhythmghai/multilingual-sentiment-and-emotion-analysis-dataset  
2. H. Devlin et al., “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” NAACL-HLT, 2019.  
3. V. Sanh et al., “DistilBERT, a distilled version of BERT,” arXiv:1910.01108, 2019.  
4. S. Bird, E. Klein, and E. Loper, *Natural Language Processing with Python*, 1st ed., O’Reilly Media, 2009.

---

Author: kristina basnet
Date: February 7, 2026  

