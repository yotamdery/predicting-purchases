# 🛒 Purchase Prediction

**Author:** Yotam Dery  
**Date:** 2025-04-02  

---

## 📌 Overview
This project builds an **end-to-end machine learning pipeline** to predict whether a user will purchase a product based on their **shopping behavior and product features**.  
The workflow covers **EDA, feature engineering, preprocessing, model training (Random Forest & XGBoost), evaluation, and final prediction**.  

---

## 📂 Dataset
Two datasets are provided:  

- **`interview_dataset_train.csv`** — Training data with features and target (`tag`)  
- **`interview_dataset_test_no_tags.csv`** — Test data without labels (to be predicted)  

### Key Features
- **Behavioral**: `#viewed_ads`, `#times_visited_website`, `#products_in_cart`  
- **Product**: `target_product_price`, `target_product_description_length`, `target_product_category`  
- **Demographics**: `age`, `shopper_segment`  
- **Other**: `delivery_time`, `target_product_price_color`, `timestamp`  

### Target
- **`tag`**: Binary variable  
  - **0** = No purchase  
  - **1** = Purchase  

---

## 🔍 Analysis Approach

1. **Data Exploration**
   - Checked class imbalance (slight skew → ROC-AUC chosen as primary metric).  
   - Explored numeric & categorical distributions, outliers, and correlations.  
   - Identified meaningful relationships:  
     - `#products_in_cart` strongly linked to higher purchase probability.  
     - `age` not strongly predictive.  
     - Shopper segments (e.g., heavy shoppers) show clear differences in conversion rates.  

2. **Feature Engineering**
   - Created **behavioral ratios** (e.g., `products_in_cart / viewed_ads`).  
   - Encoded **hour of interaction** with sine/cosine transformation.  
   - Applied **categorical encoding**:  
     - Label/ordinal encoding for low-cardinality features.  
     - One-hot encoding for high-cardinality features.  

3. **Preprocessing**
   - Missing values imputed (median for numeric, mode for categorical).  
   - Built pipelines with **ColumnTransformer** for reproducibility and no leakage.  

4. **Model Training**
   - Two models trained & tuned with **GridSearchCV**:  
     - **Random Forest Classifier**  
     - **XGBoost Classifier**  
   - Evaluation metrics: **ROC AUC, Precision, Recall, Confusion Matrix**.  

5. **Model Selection**
   - **XGBoost achieved the best ROC AUC and recall balance**, chosen as final model.  

---

## 📊 Results

- **Random Forest**: Reasonable baseline, weaker calibration.  
- **XGBoost**: Superior ROC AUC, better probability estimates, robust across folds.  

➡️ **XGBoost selected for final predictions**.  

---

## 🚀 Usage

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd purchase-prediction
```

### 2. Create environment & install dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
