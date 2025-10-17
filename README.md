# DataSynthis_ML_JobTask 

A time-series forecasting project for **stock price prediction** using multiple models — ARIMA, Theta, LSTM, and Prophet.  
Deployed on Hugging Face for demonstration and inference.

---

## Overview

This project predicts future **NVIDIA stock prices** based on 10 years of historical daily data.  
It compares the performance of traditional statistical models and modern deep learning models.

### Models Implemented
- **ARIMA** – Captures linear trends and seasonality in stock data.
- **Theta** – A robust and simple time-series forecasting model.
- **LSTM** – Deep learning model capable of learning long-term dependencies.
- **Prophet** – Facebook’s decomposable time-series model for trend and seasonality.

---

## 📊 Model Performance (Rolling Window Evaluation)

| Model   | RMSE  | MAPE   |
|----------|--------|--------|
| ARIMA   | 3.7530 | 0.0242 |
| Theta   | 3.6100 | 0.0229 |
| LSTM    | 6.9222 | 0.0444 |
| Prophet | 9.6328 | 0.0665 |

✅ **Theta model** achieved the best overall performance.

---

## Features

- Data preprocessing & normalization  
- Rolling window training & evaluation  
- Comparison of classical and neural forecasting methods  
- Clean visualizations of predictions  

---

## Deployment

You can deploy this project to Hugging Face Spaces using:
- **Gradio** 
- Pretrained `.pkl` or `.h5` models uploaded in the repo

Example Hugging Face Space Name:  
`DataSynthis_ML_JobTask`

---

## Requirements

```bash
pip install numpy pandas statsmodels prophet tensorflow
