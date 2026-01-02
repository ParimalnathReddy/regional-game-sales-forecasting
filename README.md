# 🎮 Video Game Sales Analytics & Forecasting (EU & JP)

## 📌 Summary

Built an end-to-end data science project to help a video game vendor (**PulsePlay**) understand regional market preferences and forecast sales in **Europe (EU)** and **Japan (JP)** using **interpretable machine learning** and **statistical validation**.

Focus: **real business decisions, not toy modeling**.

---

## 🎯 Business Problem

Global game strategies fail because **EU and JP markets behave differently**.

PulsePlay needed to understand:
- Which **game characteristics drive sales** in each region
- How to **forecast regional sales reliably**
- Whether predictions are **statistically better than random guessing**

---

## 🧠 What I Did

- Cleaned and preprocessed historical video game sales data
- Performed **region-specific exploratory analysis** using average sales normalization
- Identified **top-performing genres, platforms, and developers** by region
- Trained and evaluated multiple models; selected **Ridge Regression** for stability and interpretability
- Forecasted **2016 EU and JP sales**
- Validated results using **Wilcoxon permutation testing**

---

## 📈 Key Results

- Clear **EU vs JP preference differences** across genres and platforms
- **Ridge Regression** achieved the best RMSE and R² among tested models
- Statistical testing confirmed predictions were **significantly better than baseline**

**Wilcoxon Test Results:**
- **EU p-value:** 0.003  
- **JP p-value:** 0.013  

---

## 🛠️ Tech Stack

- Python  
- pandas, NumPy  
- scikit-learn, SciPy  
- Jupyter Notebook  
- matplotlib  

---

## 💼 Skills Demonstrated

- Applied Machine Learning
- Feature Engineering
- Model Selection & Evaluation
- Statistical Hypothesis Testing
- Business-Driven Analytics
- Data Storytelling

---

## 📂 Repository Structure

```bash
regional-game-sales-forecasting/
├── README.md                         # Project overview and documentation
├── data/
│   └── Dataset.csv                   # Cleaned historical video game sales data
├── notebooks/
│   └── regional-game-sales-forecasting.ipynb
│                                      # EDA, feature engineering, modeling, and forecasting
├── src/
│   ├── permutation_testing.py        # Statistical validation (Wilcoxon / permutation tests)
│   └── permutation_testing_utils.py  # Helper functions for testing and evaluation
├── presentation/
│   └── regional-game-sales-forecasting.pptx
│                                      # Executive-level summary and business insights
