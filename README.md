🎮 Video Game Sales Analytics & Forecasting (EU & JP)

📌 Summary

Built an end-to-end data science project to help a video game vendor (PulsePlay) understand regional market preferences and forecast sales in Europe (EU) and Japan (JP) using interpretable machine learning and statistical validation.

Focus: real business decisions, not toy modeling.

🎯 Business Problem
Global game strategies fail because EU and JP markets behave differently.

PulsePlay needed to know:

What game characteristics drive sales in each region
How to forecast regional sales reliably
Whether predictions are statistically better than random guessing

🧠 What I Did

Cleaned & preprocessed historical video game sales data
Performed region-specific exploratory analysis using average sales normalization
Identified top-performing genres, platforms, and developers by region
Trained and evaluated multiple models; selected Ridge Regression for stability and interpretability
Forecasted 2016 EU & JP sales
Validated results using Wilcoxon permutation testing

📈 Key Results

Clear EU vs JP preference differences across genres and platforms
Ridge Regression achieved best RMSE and R² among tested models
Statistical validation confirmed predictions were significantly better than baseline
            
            EU p-value: 0.003
            JP p-value: 0.013

🛠️ Tech Stack

Python, pandas, NumPy, scikit-learn, SciPy, Jupyter, matplotlib

💼 Skills Demonstrated
Applied Machine Learning
Feature Engineering
Model Selection & Evaluation
Statistical Hypothesis Testing
Business-driven Analytics
Data Storytelling


📂 Repository Structure


├── data/
│   ├── CSE_801_Dataset.csv              # Cleaned historical sales data
│
├── notebooks/
│   └── CSE_801_Group_Project.ipynb      # Full EDA + modeling pipeline
│
├── src/
│   ├── permutation_testing.py           # Statistical n
│
├── presentation/
│   └── ITM_891_Final_Presentation.pptx  # project summary



👤 Author

Parimal
Data Scientist | Analytics Engineer
Applied ML • Market Analytics • Forecasting