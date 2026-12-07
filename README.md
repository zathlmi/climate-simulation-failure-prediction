# Climate Simulation Failure Prediction

## 📌 Overview
An end-to-end imbalanced Machine Learning pipeline developed to predict climate simulation crashes (8.5% crash rate) by optimizing feature selection and model recall.

## 🔍 Methodology
- **Feature Selection:** Reduced 18 input features down to the top 6 most impactful features using **ANOVA** and **Mutual Information**.
- **Model Tuning:** Trained and tuned 4 models (**Decision Tree, Random Forest, Logistic Regression, Keras MLP**) using **5-fold GridSearchCV** with balanced class weights to handle class imbalance.

## 📊 Key Results
- **Keras MLP:** Achieved **92.6% accuracy**.
- **Logistic Regression:** Achieved **0.80 Macro F1** and **88.9% crash recall**.

## 🛠️ Tech Stack
`Python` • `Pandas` • `NumPy` • `Scikit-learn` • `TensorFlow/Keras`
