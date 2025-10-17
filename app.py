import gradio as gr
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from tensorflow.keras.models import load_model

#Load other models
models = {}
for name, file in {
    "ARIMA": "arima_rolling_model.pkl",
    "Prophet": "prophet_rolling_model.pkl",
    "Theta": "theta_rolling_model.pkl"
}.items():
    try:
        with open(file, "rb") as f:
            models[name] = pickle.load(f)
    except Exception as e:
        print(f"Error loading {file}: {e}")

# Load LSTM model and scaler
try:
    lstm_model = load_model("lstm_model.h5")
    with open("LSTM.pkl", "rb") as f:
        lstm_scaler = pickle.load(f)
    print(" LSTM model and scaler loaded successfully!")
except Exception as e:
    print(f"Error loading LSTM model/scaler: {e}")
    lstm_model = None
    lstm_scaler = None

SEQ_LENGTH = 30  

#  Forecast function
def forecast(model_choice, days: int = 30):
    try:
        if model_choice == "LSTM":
            if lstm_model is None or lstm_scaler is None:
                return pd.DataFrame({"Error": ["LSTM model or scaler not loaded."]}), None

            last_seq = np.random.rand(SEQ_LENGTH, 1)
            last_seq = lstm_scaler.transform(last_seq)
            seq = last_seq.copy()
            preds = []

            for _ in range(days):
                x = seq.reshape((1, SEQ_LENGTH, 1))
                p = lstm_model.predict(x, verbose=0)[0, 0]
                preds.append(p)
                seq = np.append(seq[1:], p) 

            forecast_values = lstm_scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()

        elif model_choice == "ARIMA":
            model = models.get("ARIMA")
            fc = model.get_forecast(steps=days)
            forecast_values = np.array(fc.predicted_mean)

        elif model_choice == "Theta":
            model = models.get("Theta")
            forecast_values = model.forecast(days)

        elif model_choice == "Prophet":
            model = models.get("Prophet")
            future = model.make_future_dataframe(periods=days)
            fc = model.predict(future)
            forecast_values = fc["yhat"].values[-days:]

        else:
            return pd.DataFrame({"Error": [f"Unknown model {model_choice}"]}), None

        # Dates for forecast
        dates = pd.date_range(start=datetime.today(), periods=days)
        forecast_df = pd.DataFrame({"Date": dates, "Forecast": forecast_values})

        # Plot forecast
        plt.figure(figsize=(8, 4))
        plt.plot(dates, forecast_values, label=f"{model_choice} Forecast", color="blue")
        plt.title(f"{model_choice} Stock Price Forecast ({days} days)")
        plt.xlabel("Date")
        plt.ylabel("Forecasted Price")
        plt.legend()
        plt.grid(True)
        plot_path = "forecast_plot.png"
        plt.savefig(plot_path)
        plt.close()

        return forecast_df, plot_path

    except Exception as e:
        return pd.DataFrame({"Error": [str(e)]}), None

# Gradio UI
iface = gr.Interface(
    fn=forecast,
    inputs=[
        gr.Dropdown(["ARIMA", "Prophet", "Theta", "LSTM"], label="Select Model"),
        gr.Slider(1, 90, step=1, label="Forecast Horizon (days)")
    ],
    outputs=[
        "dataframe",
        gr.Image(type="filepath", label="Forecast Plot")
    ],
    title=" Stock Price Forecasting",
    description="Select a model (ARIMA, Prophet, Theta, LSTM) to forecast stock prices and view the plot."
)

if __name__ == "__main__":
    iface.launch()
