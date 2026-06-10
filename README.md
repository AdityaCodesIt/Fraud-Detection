# 🔍 Financial Fraud Detection App

A machine learning project built to identify fraudulent transactions in financial transaction systems. The project includes a Jupyter notebook outlining the data analysis/modeling process and a companion **Streamlit web application** that lets you test the trained model interactively.

---

## 📊 Dataset & The Imbalance Challenge

The model was trained on the `AIML Dataset.csv` dataset, which contains **over 6.3 million transaction records**. 

A major challenge in fraud detection is handling severe class imbalance:
- **Non-Fraud Transactions**: 6,354,407 (99.87%)
- **Fraud Transactions**: 8,213 (0.13%)

To ensure the model learns to identify actual fraud rather than simply predicting "not fraud" for every transaction, the training workflow handles this class imbalance using model-weighting techniques.

---

## 🧠 Model Architecture & Evaluation

The training process is detailed in the `analysis_model.ipynb` notebook. The pipeline consists of:

1. **Pre-processing**:
   - **Numerical Features** (`amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`): Scaled using `StandardScaler`.
   - **Categorical Feature** (`type`): One-hot encoded using `OneHotEncoder`.
2. **Classifier**:
   - **Logistic Regression** initialized with `class_weight='balanced'` to offset the imbalanced class ratio.

### Performance Metrics (Test Set):
- **Overall Accuracy**: **94.6%**
- **Fraud Recall**: **94%** (The model successfully catches 94% of all actual fraud transactions)
- **Macro Average Recall**: **94%**

The final trained pipeline was exported as `fraud_detection_pipeline.pkl` using `joblib`.

---

## 🖥️ Web App Interface

The application interface is built with **Streamlit** and is housed in `fraud_detection.py`. It allows users to:
1. Select a transaction type (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEPOSIT`).
2. Input the transaction amount.
3. Input the sender's origin balance (before and after the transaction).
4. Input the receiver's destination balance (before and after the transaction).
5. Click **Predict** to run the details through the ML pipeline and see if the transaction is flagged as fraud.

---

## 🛠️ How to Setup & Run

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Install Dependencies
Clone the repository, initialize your virtual environment, and install the required libraries:
```bash
# Set up a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install streamlit pandas scikit-learn joblib
```

### 3. Run the App
To launch the interactive Streamlit user interface, run:
```bash
streamlit run fraud_detection.py
```
This will open up a local server address (usually `http://localhost:8501`) in your default web browser where you can test out predictions.

---

## 📂 File Structure

- `analysis_model.ipynb` — Jupyter notebook showing data cleaning, EDA, visualization, and model training.
- `fraud_detection.py` — The Streamlit application python script.
- `fraud_detection_pipeline.pkl` — The saved trained model pipeline.
- `.gitignore` — Ignores local packages and the heavy 493MB dataset to prevent pushing bloated files to GitHub.
