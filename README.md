# Fraud Detection System

A simple machine learning assignment/project to detect fraudulent transactions in financial records using anomaly detection and classification techniques.

## Overview
Because fraud is rare (approx 1% of transactions), learning to classify it is difficult due to heavy class imbalance. This project experiments with two strategies:
1. **Isolation Forest:** Finding anomalies/outliers without labels.
2. **Random Forest Classifier with SMOTE:** Balancing the training data by synthesizing minority instances (fraud cases) using SMOTE, and then classifying.

### Metrics Evaluated
- **F1-Score**
- **AUC-ROC**

## Files included
- `fraud_detection.py`: Main script to generate data, train, and test models.
- `requirements.txt`: Required python packages for this project.

## How to use
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script:
   ```bash
   python fraud_detection.py
   ```
