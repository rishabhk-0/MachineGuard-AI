# MachineGuard AI 🛠️

A machine learning project for predicting machine failures and detecting unusual sensor behavior.

I built this project to learn how machine learning can be used in predictive maintenance. The idea is to use machine sensor readings to predict possible failures and identify unusual patterns in sensor data.

## What it does

MachineGuard AI has three main sections:

- **AI4I Machine Failure Prediction:** Uses a Random Forest classifier to estimate whether a machine may fail based on its operating conditions.
- **MetroPT-3 Anomaly Detection:** Uses Isolation Forest to identify unusual patterns in sensor readings.
- **CSV Sensor Monitoring:** Allows users to upload their own sensor CSV files and explore unusual readings using basic statistical checks and anomaly detection.

## Models and tools

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Random Forest
- Isolation Forest
- Matplotlib

## How it works

For the AI4I dataset, I used features such as air temperature, process temperature, rotational speed, torque, and tool wear.

I also created additional features from the existing sensor readings:

- Power proxy from torque and rotational speed
- Torque-to-speed ratio
- Difference between process temperature and air temperature

The AI4I model uses a probability threshold of **0.30** to classify possible failures. This threshold is used in the current prototype and should not be considered universally optimal.

The MetroPT-3 section uses a trained anomaly-detection pipeline to identify sensor readings that differ from normal patterns.

## Run locally

1. Clone this repository:

   ```bash
   git clone https://github.com/rishabhk-0/MachineGuard-AI.git
   cd MachineGuard-AI
   ```

2. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   streamlit run app.py
   ```

Replace `YOUR_USERNAME` with your GitHub username.

## Project files

- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies
- `machineguard_model.pkl` — Trained AI4I failure prediction model
- `machineguard_features.pkl` — AI4I model feature information
- `metropt3_anomaly_model.pkl` — Trained MetroPT-3 anomaly detection pipeline
- `metropt3_features.pkl` — MetroPT-3 feature information

## Datasets and credits

This project uses the following datasets:

- **AI4I 2020 Predictive Maintenance Dataset:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **MetroPT-3 Dataset:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/791/metropt3+dataset)

The datasets are licensed under CC BY 4.0. Please refer to the original dataset pages for details and attribution requirements.

## Limitations

This is a learning and portfolio project, not a certified industrial safety system. Predictions can be incorrect, and some actual failures may be missed. The anomaly detection results also need to be interpreted in the context of the machine and its operating conditions.

## Current status

The Streamlit application and trained models are included in this repository. Update this section once the app has been successfully deployed online.
