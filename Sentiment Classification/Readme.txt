#IMDb Movie Review Sentiment Analysis (Task 3)

Project Overview
This project performs **sentiment analysis** on the **IMDb movie reviews dataset** using **classical machine learning techniques**.  
The goal is to classify movie reviews as **positive** or **negative** based on their textual content.

The project uses:
- Advanced **text preprocessing**
- **TF-IDF word + character n-grams**
- **Logistic Regression** and **Linear SVM**
- Model evaluation with multiple metrics
- Visualization for interpretability


#Dataset
- **IMDb Large Movie Review Dataset**
- 50,000 reviews
  - 25,000 training samples
  - 25,000 testing samples
- Balanced classes: Positive & Negative

Dataset structure:
aclImdb/
├── train/
│ ├── pos/
│ └── neg/
└── test/
├── pos/
└── neg/


---

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- SciPy
- Matplotlib, Seaborn
- WordCloud
- Joblib

---

## Machine Learning Pipeline

### Data Loading
- Extracted IMDb dataset from ZIP
- Loaded reviews from positive & negative folders
- Created structured DataFrames for train and test sets

### Text Preprocessing
- Lowercasing
- HTML tag removal
- URL removal
- Non-alphabetic character removal
- Whitespace normalization

###  Feature Engineering
- **Word-level TF-IDF** (unigrams & bigrams)
- **Character-level TF-IDF** (3–5 grams)
- Combined both representations using sparse matrices

### Model Training
- **Logistic Regression**
- **Linear Support Vector Machine (SVM)**

### Model Evaluation
- Accuracy score
- Precision, Recall, F1-score
- Confusion Matrix
- Class distribution visualization

### Model Persistence
Saved trained models and vectorizers using `joblib`:
- TF-IDF word vectorizer
- TF-IDF character vectorizer
- Logistic Regression model
- Linear SVM model

### Prediction on New Reviews
Custom function to predict sentiment for user-input reviews using both models.



## Results Summary
- Both models achieved **high accuracy** on test data
- Linear SVM slightly outperformed Logistic Regression
- Character n-grams helped handle spelling variations
- Balanced dataset ensured unbiased classification


##Visualizations Included
- Sentiment class distribution
- Confusion matrices for both models
- Word clouds for positive and negative reviews

---


