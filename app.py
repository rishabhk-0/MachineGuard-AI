import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

st.set_page_config(
    page_title="MachineGuard AI",
    page_icon="⚙️",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_artifact(filename):
    return joblib.load(os.path.join(BASE_DIR, filename))


st.title("⚙️ MachineGuard AI")
st.subheader("Machine Failure Prediction and Sensor Monitoring")
st.write(
    "Use the AI4I model, MetroPT-3 model, or upload your own sensor data."
)

st.warning(
    "This is a student project. Predictions and anomaly flags are estimates, "
    "not confirmation of a machine failure."
)

# Load the saved models and feature names.
try:
    ai4i_model = load_artifact("machineguard_model.pkl")
    ai4i_features = load_artifact("machineguard_features.pkl")
    metropt3_model = load_artifact("metropt3_anomaly_model.pkl")
    metropt3_features = load_artifact("metropt3_features.pkl")
except Exception as e:
    st.error(
        "Could not load the saved models. Keep app.py and these four files "
        "in the same folder: machineguard_model.pkl, machineguard_features.pkl, "
        "metropt3_anomaly_model.pkl, metropt3_features.pkl."
    )
    st.exception(e)
    st.stop()


generic_tab, ai4i_tab, metro_tab = st.tabs([
    "🧪 Plug-and-Play CSV Monitoring",
    "🔧 AI4I — Failure Prediction",
    "📊 MetroPT-3 — Anomaly Detection"
])


# --------------------------------------------------
# TAB 1: AI4I FAILURE PREDICTION
# --------------------------------------------------
with ai4i_tab:
    st.header("AI4I Machine Failure Prediction")

    st.write(
        "Enter one machine's readings or upload a CSV to predict "
        "failure for multiple rows."
    )

    st.subheader("Upload AI4I CSV")
    st.write(
        "Required columns: Type, Air temperature [K], "
        "Process temperature [K], Rotational speed [rpm], "
        "Torque [Nm], Tool wear [min]."
    )

    ai4i_file = st.file_uploader(
        "Choose AI4I CSV file",
        type=["csv"],
        key="ai4i_upload"
    )

    if ai4i_file is not None:
        try:
            ai4i_data = pd.read_csv(ai4i_file)

            required_ai4i = [
                "Type",
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]"
            ]

            missing = [
                col for col in required_ai4i
                if col not in ai4i_data.columns
            ]

            if missing:
                st.error(
                    "Missing required columns: " + ", ".join(missing)
                )
            else:
                batch = ai4i_data.copy()

                type_mapping = {"L": 0, "M": 1, "H": 2}
                batch["Type"] = (
                    batch["Type"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .map(type_mapping)
                )

                numeric_columns = [
                    "Air temperature [K]",
                    "Process temperature [K]",
                    "Rotational speed [rpm]",
                    "Torque [Nm]",
                    "Tool wear [min]"
                ]

                for col in numeric_columns:
                    batch[col] = pd.to_numeric(
                        batch[col], errors="coerce"
                    )

                batch["Power Proxy [Nm].[rpm]"] = (
                    batch["Torque [Nm]"]
                    * batch["Rotational speed [rpm]"]
                )

                batch["Torque Speed Ratio[Nm/rpm]"] = (
                    batch["Torque [Nm]"]
                    / batch["Rotational speed [rpm]"].replace(0, np.nan)
                )

                batch["Temp Difference[K]"] = (
                    batch["Process temperature [K]"]
                    - batch["Air temperature [K]"]
                )

                missing_features = [
                    col for col in ai4i_features
                    if col not in batch.columns
                ]

                if missing_features:
                    st.error(
                        "The saved AI4I model expects different features: "
                        + ", ".join(missing_features)
                    )
                else:
                    model_data = batch[ai4i_features].replace(
                        [np.inf, -np.inf], np.nan
                    )

                    valid_mask = model_data.notna().all(axis=1)
                    valid_data = model_data.loc[valid_mask]

                    if valid_data.empty:
                        st.error(
                            "No valid rows found. Check your numeric values "
                            "and make sure Type contains L, M, or H."
                        )
                    else:
                        threshold = 0.30

                        classes = list(ai4i_model.classes_)
                        failure_index = classes.index(1)

                        probabilities = ai4i_model.predict_proba(valid_data)[:, failure_index]
                        predictions = (probabilities >= threshold).astype(int)
                        results = ai4i_data.loc[
                            valid_data.index
                        ].copy()

                        results["Failure prediction"] = np.where(
                            predictions == 1,
                            "Potential failure",
                            "Normal"
                        )

                        if hasattr(ai4i_model, "predict_proba"):
                            classes = list(ai4i_model.classes_)
                            if 1 in classes:
                                probabilities = (
                                    ai4i_model.predict_proba(valid_data)
                                    [:, classes.index(1)]
                                )
                                results["Failure probability"] = (
                                    probabilities.round(4)
                                )

                        st.subheader("Batch prediction results")
                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        st.download_button(
                            "Download AI4I predictions",
                            data=results.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="ai4i_predictions.csv",
                            mime="text/csv",
                            key="download_ai4i"
                        )

                    invalid_count = int((~valid_mask).sum())
                    if invalid_count:
                        st.warning(
                            f"{invalid_count} invalid row(s) were skipped."
                        )

        except Exception as e:
            st.error(f"Could not process AI4I CSV: {e}")

    st.divider()
    st.subheader("Or enter one machine's readings")

    with st.form("ai4i_form"):
        machine_type = st.selectbox(
            "Machine Type", ["L", "M", "H"]
        )
        air_temp = st.number_input(
            "Air Temperature (K)", value=300.0
        )
        process_temp = st.number_input(
            "Process Temperature (K)", value=310.0
        )
        speed = st.number_input(
            "Rotational Speed (rpm)", min_value=1, value=1500
        )
        torque = st.number_input(
            "Torque (Nm)", min_value=0.0, value=40.0
        )
        tool_wear = st.number_input(
            "Tool Wear (min)", min_value=0, value=100
        )

        ai4i_submit = st.form_submit_button(
            "Predict Machine Failure"
        )

    if ai4i_submit:
        type_mapping = {"L": 0, "M": 1, "H": 2}

        values = {
            "Type": type_mapping[machine_type],
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Power Proxy [Nm].[rpm]": torque * speed,
            "Torque Speed Ratio[Nm/rpm]": torque / speed,
            "Temp Difference[K]": process_temp - air_temp
        }

        try:
            input_df = pd.DataFrame(
                [[values[name] for name in ai4i_features]],
                columns=ai4i_features
            )

            threshold = 0.30

            classes = list(ai4i_model.classes_)
            failure_index = classes.index(1)
            probability = ai4i_model.predict_proba(input_df)[0][failure_index]
            prediction = int(probability >= threshold)
            if hasattr(ai4i_model, "predict_proba"):
                classes = list(ai4i_model.classes_)
                if 1 in classes:
                    probability = ai4i_model.predict_proba(
                        input_df
                    )[0][classes.index(1)]
                    st.metric(
                        "Estimated failure probability",
                        f"{probability:.1%}"
                    )

            if prediction == 1:
                st.error("Potential failure predicted.")
            else:
                st.success("The model predicts normal operation.")

        except Exception as e:
            st.error(f"AI4I prediction error: {e}")


# --------------------------------------------------
# TAB 2: METROPT-3 ANOMALY DETECTION
# --------------------------------------------------
with metro_tab:
    st.header("MetroPT-3 Sensor Anomaly Detection")

    st.write(
        "Upload sensor data for batch anomaly detection, "
        "or enter one set of readings manually."
    )

    st.subheader("Upload MetroPT-3 CSV")
    st.write(
        "Required numeric columns: TP2, TP3, H1, DV_pressure, "
        "Oil_temperature, Motor_current."
    )

    metro_file = st.file_uploader(
        "Choose MetroPT-3 CSV file",
        type=["csv"],
        key="metropt3_upload"
    )

    if metro_file is not None:
        try:
            metro_data = pd.read_csv(metro_file)

            missing = [
                col for col in metropt3_features
                if col not in metro_data.columns
            ]

            if missing:
                st.error(
                    "Missing required columns: " + ", ".join(missing)
                )
            else:
                model_data = metro_data[
                    metropt3_features
                ].apply(pd.to_numeric, errors="coerce")

                model_data = model_data.replace(
                    [np.inf, -np.inf], np.nan
                )

                valid_mask = model_data.notna().all(axis=1)
                valid_data = model_data.loc[valid_mask]

                if valid_data.empty:
                    st.error(
                        "No valid rows found. Check that all six "
                        "sensor columns contain numeric values."
                    )
                else:
                    predictions = metropt3_model.predict(valid_data)
                    scores = metropt3_model.decision_function(valid_data)

                    results = metro_data.loc[
                        valid_data.index
                    ].copy()

                    results["Detection"] = np.where(
                        predictions == -1, "Anomaly", "Normal"
                    )
                    results["Anomaly score"] = scores.round(5)

                    st.subheader("Batch detection results")
                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    st.metric(
                        "Rows flagged as anomalies",
                        int((predictions == -1).sum())
                    )

                    st.download_button(
                        "Download MetroPT-3 results",
                        data=results.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="metropt3_anomaly_results.csv",
                        mime="text/csv",
                        key="download_metropt3"
                    )

                invalid_count = int((~valid_mask).sum())
                if invalid_count:
                    st.warning(
                        f"{invalid_count} row(s) with missing or invalid "
                        "sensor values were skipped."
                    )

        except Exception as e:
            st.error(f"Could not process MetroPT-3 CSV: {e}")

    st.info(
        "An anomaly is not a confirmed failure. Sensor units and "
        "preprocessing must match the model's training data."
    )

    st.divider()
    st.subheader("Or enter one set of sensor readings")

    defaults = {
        "TP2": 0.0,
        "TP3": 0.0,
        "H1": 0.0,
        "DV_pressure": 0.0,
        "Oil_temperature": 40.0,
        "Motor_current": 1.5
    }

    with st.form("metropt3_form"):
        metro_values = {}

        for name in metropt3_features:
            metro_values[name] = st.number_input(
                name,
                value=float(defaults.get(name, 0.0)),
                format="%.5f"
            )

        metro_submit = st.form_submit_button(
            "Detect Sensor Anomaly"
        )

    if metro_submit:
        try:
            metro_input = pd.DataFrame(
                [[metro_values[name] for name in metropt3_features]],
                columns=metropt3_features
            )

            prediction = int(
                metropt3_model.predict(metro_input)[0]
            )
            score = float(
                metropt3_model.decision_function(metro_input)[0]
            )

            st.metric("Anomaly score", f"{score:.5f}")

            if prediction == -1:
                st.error("Anomaly detected by the model.")
            else:
                st.success("No anomaly detected by the model.")

            st.dataframe(
                metro_input,
                use_container_width=True
            )

        except Exception as e:
            st.error(f"MetroPT-3 detection error: {e}")


# --------------------------------------------------
# TAB 3: GENERAL CSV SENSOR MONITORING
# --------------------------------------------------

with generic_tab:
    st.header("Plug-and-Play Sensor Monitoring")

    st.write(
        "Upload a CSV with numeric sensor readings. "
        "This tab builds a baseline from the first valid rows "
        "and does not retrain either saved model."
    )

    st.info(
        "The first 50 usable rows are used as the baseline when available. "
        "With fewer rows, results are exploratory. If the baseline itself "
        "contains anomalies, detection may be less reliable."
    )

    st.subheader("Choose Monitoring Data")

    data_option = st.radio(
        "How would you like to start?",
        ["Try Sample Data", "Upload Your Own CSV"],
        horizontal=True
    )

    raw_df = None

    if data_option == "Try Sample Data":
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        sample_path = os.path.join(BASE_DIR, "anomaly-free.csv")

        if os.path.exists(sample_path):
            raw_df = pd.read_csv(
                sample_path,
                sep=None,
                engine="python"
            )
            st.success("Sample sensor data loaded successfully!")
        else:
            st.error("Sample data file not found.")

    else:
        uploaded_csv = st.file_uploader(
            "Upload your sensor CSV file",
            type=["csv"],
            key="generic_sensor_csv"
        )

        if uploaded_csv is not None:
            uploaded_csv.seek(0)
            raw_df = pd.read_csv(
                uploaded_csv,
                sep=None,
                engine="python"
            )

    if raw_df is not None:
        try:
            raw_df.columns = raw_df.columns.str.strip()

            if raw_df.empty:
                st.error("The uploaded CSV contains no rows.")

            else:
                st.write("Sensor Data Preview")
                st.dataframe(
                    raw_df.head(10),
                    use_container_width=True
                )

                numeric_df = pd.DataFrame(index=raw_df.index)

                for col in raw_df.columns:
                    if col.strip().lower() in [
                        "datetime", "timestamp", "date"
                    ]:
                        continue

                    converted = pd.to_numeric(
                        raw_df[col], errors="coerce"
                    )

                    if converted.notna().sum() >= max(
                        3, int(0.7 * len(raw_df))
                    ):
                        numeric_df[col] = converted

                numeric_df = numeric_df.replace(
                    [np.inf, -np.inf], np.nan
                )
                numeric_df = numeric_df.dropna(
                    axis=1, how="all"
                )

                if numeric_df.shape[1] == 0:
                    st.error(
                        "No numeric sensor columns were found."
                    )
                else:
                    valid_mask = numeric_df.notna().any(axis=1)
                    usable = numeric_df.loc[valid_mask].copy()
                    original_rows = raw_df.loc[valid_mask].copy()

                    if len(usable) < 5:
                        st.error(
                            "At least 5 rows with numeric readings "
                            "are required."
                        )
                    else:
                        baseline_n = min(50, len(usable))
                        baseline = usable.iloc[:baseline_n].copy()

                        imputer = SimpleImputer(strategy="median")
                        baseline_array = imputer.fit_transform(baseline)
                        all_array = imputer.transform(usable)

                        means = np.mean(baseline_array, axis=0)
                        stds = np.std(baseline_array, axis=0)
                        safe_stds = np.where(stds == 0, 1.0, stds)

                        z_array = (
                            all_array - means
                        ) / safe_stds

                        row_max_abs_z = np.max(
                            np.abs(z_array), axis=1
                        )

                        z_threshold = 3.0
                        contamination = 0.05

                        iso = IsolationForest(
                            n_estimators=200,
                            contamination=contamination,
                            random_state=42
                        )
                        iso.fit(baseline_array)

                        iso_predictions = iso.predict(all_array)
                        iso_scores = iso.decision_function(all_array)

                        z_flags = row_max_abs_z >= z_threshold
                        iso_flags = iso_predictions == -1
                        combined_flags = z_flags | iso_flags

                        result = original_rows.copy()
                        result["Baseline row"] = (
                            np.arange(len(usable)) < baseline_n
                        )
                        result["Max absolute Z-score"] = np.round(
                            row_max_abs_z, 3
                        )
                        result["Z-score anomaly"] = z_flags
                        result["Isolation Forest anomaly"] = iso_flags
                        result["Anomaly flagged"] = combined_flags
                        result["Isolation Forest score"] = np.round(
                            iso_scores, 5
                        )

                        status = (
                            "CALIBRATING"
                            if len(usable) < 50
                            else "MONITORING"
                        )

                        st.subheader(f"System status: {status}")

                        col1, col2, col3 = st.columns(3)
                        col1.metric("Rows analyzed", len(result))
                        col2.metric(
                            "Rows flagged",
                            int(combined_flags.sum())
                        )
                        col3.metric(
                            "Flagged percentage",
                            f"{combined_flags.mean() * 100:.1f}%"
                        )

                        st.subheader("Sensor anomaly results")
                        st.dataframe(
                            result,
                            use_container_width=True
                        )

                        sensor_to_plot = st.selectbox(
                            "Choose a sensor for the trend plot",
                            options=list(usable.columns),
                            key="generic_sensor_plot_column"
                        )

                        plot_values = usable[
                            sensor_to_plot
                        ].to_numpy()
                        row_numbers = np.arange(len(usable))
                        flagged_positions = np.where(
                            combined_flags
                        )[0]

                        fig, ax = plt.subplots(figsize=(11, 4))
                        ax.plot(
                            row_numbers,
                            plot_values,
                            label=sensor_to_plot,
                            linewidth=1.3
                        )

                        if len(flagged_positions):
                            ax.scatter(
                                flagged_positions,
                                plot_values[flagged_positions],
                                color="red",
                                label="Flagged rows",
                                zorder=3
                            )

                        ax.axvline(
                            baseline_n - 1,
                            linestyle="--",
                            label="Baseline end"
                        )
                        ax.set_xlabel("Valid row index")
                        ax.set_ylabel(sensor_to_plot)
                        ax.set_title(
                            f"{sensor_to_plot}: sensor readings"
                        )
                        ax.legend()
                        ax.grid(True, alpha=0.25)

                        st.pyplot(fig)
                        plt.close(fig)

                        st.download_button(
                            "Download anomaly report CSV",
                            data=result.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="machineguard_anomaly_report.csv",
                            mime="text/csv",
                            key="download_generic_report"
                        )

        except Exception as e:
            st.error(f"Could not process the CSV: {e}")



st.divider()
st.caption(
    "MachineGuard AI | AI4I failure prediction | "
    "MetroPT-3 anomaly detection | General CSV monitoring"
)
