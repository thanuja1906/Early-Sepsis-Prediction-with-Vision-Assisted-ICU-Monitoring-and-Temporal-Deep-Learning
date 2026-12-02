
from pathlib import Path
import sys
import io
import uuid
import hashlib

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from streamlit_webrtc import webrtc_streamer, WebRtcMode


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.live_rppg import (
    LiveRPPGProcessor,
    process_rgb_samples
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ICU Patient Monitoring",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# MODEL FEATURES
# ============================================================

FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
    "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
    "Magnesium", "Phosphate", "Potassium", "Bilirubin_total",
    "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets", "Age", "Gender", "Unit1", "Unit2",
    "HospAdmTime", "ICULOS"
]


# ============================================================
# WEBCAM PROCESSOR REGISTRY
# ============================================================

CAMERA_PROCESSORS = {}


def create_camera_factory(camera_key):

    def factory():
        processor = LiveRPPGProcessor()
        CAMERA_PROCESSORS[camera_key] = processor
        return processor

    return factory


# ============================================================
# SESSION STATE
# ============================================================

defaults = {
    "patients": {},
    "active_patient": None,
    "show_registration": False,
    "clinical_data": {},
    "lab_data": {},
    "predictions": {},
    "vision_results": {},
    "vision_samples": {},
    "recording_generation": {},
    "clinical_upload_hash": {},
    "lab_upload_hash": {}
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = (
            value.copy() if isinstance(value, dict) else value
        )


# ============================================================
# PAGE STYLE
# ============================================================

st.markdown("""
<style>
.stApp {
    background: #f4f7fb;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

.main-heading {
    color: #12345a;
    font-size: 32px;
    font-weight: 750;
}

.subheading {
    color: #64748b;
    font-size: 14px;
}

.step-title {
    color: #12345a;
    font-size: 21px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-heading">ICU Patient Monitoring System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subheading">'
    'Vision-assisted monitoring and clinical time-series research'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# PATIENT REGISTRATION
# ============================================================

def registration_page():

    st.markdown(
        '<div class="step-title">Patient Registration</div>',
        unsafe_allow_html=True
    )

    st.write("Enter the details of the demonstration patient.")

    with st.form("new_patient_form", clear_on_submit=True):

        c1, c2 = st.columns(2)

        with c1:
            name = st.text_input("Patient Name")

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=55
            )

            gender = st.selectbox(
                "Gender",
                ["Male", "Female", "Other"]
            )

        with c2:
            patient_id = st.text_input(
                "Patient ID",
                value=f"DEMO-{uuid.uuid4().hex[:8].upper()}"
            )

            ward = st.text_input("ICU / Ward")

            admission_date = st.date_input("Admission Date")

        submitted = st.form_submit_button(
            "Register and Open Patient Workspace",
            use_container_width=True,
            type="primary"
        )

        if submitted:

            if not name.strip() or not patient_id.strip():
                st.error("Patient name and ID are required.")

            elif patient_id.strip() in st.session_state.patients:
                st.error("This patient ID already exists.")

            else:

                pid = patient_id.strip()

                st.session_state.patients[pid] = {
                    "patient_id": pid,
                    "name": name.strip(),
                    "age": int(age),
                    "gender": gender,
                    "ward": ward,
                    "admission_date": str(admission_date)
                }

                st.session_state.active_patient = pid
                st.session_state.show_registration = False

                # Initialize fresh patient-specific data.
                st.session_state.clinical_data.pop(pid, None)
                st.session_state.lab_data.pop(pid, None)
                st.session_state.predictions.pop(pid, None)
                st.session_state.vision_results.pop(pid, None)
                st.session_state.vision_samples.pop(pid, None)
                st.session_state.recording_generation.pop(pid, None)
                st.session_state.clinical_upload_hash.pop(pid, None)
                st.session_state.lab_upload_hash.pop(pid, None)

                st.success("New patient registered successfully.")
                st.rerun()


# ============================================================
# PATIENT SELECTION
# ============================================================

def patient_selection():

    if (
        not st.session_state.patients
        or st.session_state.show_registration
    ):
        registration_page()
        return None

    patients = st.session_state.patients

    c1, c2 = st.columns([4, 1])

    with c1:

        options = list(patients.keys())
        current = st.session_state.active_patient

        index = options.index(current) if current in options else 0

        selected = st.selectbox(
            "Select the patient being monitored",
            options,
            index=index,
            format_func=lambda x: (
                f"{patients[x]['name']} — {x}"
            )
        )

        st.session_state.active_patient = selected

    with c2:

        st.write("")
        st.write("")

        if st.button(
            "➕ New Patient",
            use_container_width=True,
            type="primary"
        ):
            st.session_state.show_registration = True
            st.session_state.active_patient = None
            st.rerun()

    return selected


# ============================================================
# CLINICAL CSV UPLOAD
# ============================================================

def clinical_upload(pid):

    st.markdown(
        '<div class="step-title">1. Clinical Observations</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload this patient's hourly clinical observations. "
        "The trained BiLSTM requires 39 clinical features."
    )

    uploaded = st.file_uploader(
        "Upload 24-hour clinical observations CSV",
        type=["csv"],
        key=f"clinical_{pid}"
    )

    if uploaded is not None:

        try:

            file_bytes = uploaded.getvalue()

            file_hash = hashlib.sha256(
                file_bytes
            ).hexdigest()

            previous_hash = (
                st.session_state.clinical_upload_hash.get(pid)
            )

            if file_hash != previous_hash:

                df = pd.read_csv(
                    io.BytesIO(file_bytes)
                )

                missing = [
                    feature for feature in FEATURES
                    if feature not in df.columns
                ]

                if missing:
                    st.error(
                        "Required clinical features are missing: "
                        + ", ".join(missing)
                    )
                    return

                if len(df) < 24:
                    st.error(
                        f"Your file contains {len(df)} rows. "
                        "At least 24 hourly observations are required."
                    )
                    return

                if "recorded_at" in df.columns:

                    df["recorded_at"] = pd.to_datetime(
                        df["recorded_at"],
                        errors="coerce"
                    )

                    if df["recorded_at"].isna().any():
                        st.error("Invalid timestamps found.")
                        return

                    df = df.sort_values(
                        "recorded_at"
                    ).reset_index(drop=True)

                for feature in FEATURES:
                    df[feature] = pd.to_numeric(
                        df[feature],
                        errors="coerce"
                    )

                if df[FEATURES].isna().all(axis=1).all():
                    st.error(
                        "All clinical feature values are missing."
                    )
                    return

                st.session_state.clinical_data[pid] = df
                st.session_state.clinical_upload_hash[pid] = file_hash

                # A changed clinical file invalidates the old prediction.
                st.session_state.predictions.pop(pid, None)

                st.success(
                    f"Clinical file loaded: {len(df)} observations."
                )

        except Exception as exc:
            st.error(f"Unable to read clinical CSV: {exc}")

    df = st.session_state.clinical_data.get(pid)

    if df is not None:

        st.subheader("Clinical Observation Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

        c1, c2 = st.columns(2)

        c1.metric("Hourly Observations", len(df))
        c2.metric("Model Features", len(FEATURES))

        st.caption(
            "Only this patient's uploaded clinical observations are used."
        )


# ============================================================
# LABORATORY REPORT UPLOAD
# ============================================================

def laboratory_upload(pid):

    st.markdown(
        '<div class="step-title">2. Laboratory Report</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload this patient's laboratory report in CSV or Excel format."
    )

    uploaded = st.file_uploader(
        "Upload laboratory report",
        type=["csv", "xlsx", "xls"],
        key=f"lab_{pid}"
    )

    if uploaded is not None:

        try:

            file_bytes = uploaded.getvalue()

            file_hash = hashlib.sha256(
                file_bytes
            ).hexdigest()

            previous_hash = (
                st.session_state.lab_upload_hash.get(pid)
            )

            if file_hash != previous_hash:

                if uploaded.name.lower().endswith(".csv"):
                    lab_df = pd.read_csv(io.BytesIO(file_bytes))
                else:
                    lab_df = pd.read_excel(io.BytesIO(file_bytes))

                required = {"test_name", "value"}

                if not required.issubset(lab_df.columns):
                    st.error(
                        "The report must contain test_name and value "
                        "columns. Optional columns: unit and recorded_at."
                    )
                    return

                lab_df["test_name"] = (
                    lab_df["test_name"].astype(str).str.strip()
                )

                lab_df["value"] = pd.to_numeric(
                    lab_df["value"],
                    errors="coerce"
                )

                lab_df = lab_df.dropna(
                    subset=["test_name", "value"]
                ).reset_index(drop=True)

                if lab_df.empty:
                    st.error(
                        "No valid laboratory measurements were found."
                    )
                    return

                st.session_state.lab_data[pid] = lab_df
                st.session_state.lab_upload_hash[pid] = file_hash

                st.success(
                    f"{len(lab_df)} laboratory measurements extracted."
                )

        except Exception as exc:
            st.error(f"Laboratory report error: {exc}")

    lab_df = st.session_state.lab_data.get(pid)

    if lab_df is not None:

        st.subheader("Extracted Laboratory Measurements")

        st.dataframe(
            lab_df,
            use_container_width=True,
            hide_index=True
        )

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.bar(
            lab_df["test_name"].astype(str),
            lab_df["value"]
        )

        ax.set_ylabel("Measured Value")
        ax.set_title("Uploaded Laboratory Measurements")
        ax.tick_params(axis="x", rotation=45)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_predictor():

    from backend.clinical_inference import (
        ClinicalSepsisPredictor
    )

    return ClinicalSepsisPredictor(
        threshold=0.75
    )


# ============================================================
# BI-LSTM SCORE CLASSIFICATION
# ============================================================

def classify_model_score(score):

    score = float(score)

    if score < 0.50:
        return "Low"

    elif score < 0.75:
        return "Medium"

    return "High"


# ============================================================
# CLINICAL SEPSIS PREDICTION
# ============================================================

def clinical_prediction(pid):

    st.markdown(
        '<div class="step-title">4. Clinical Sepsis Prediction</div>',
        unsafe_allow_html=True
    )

    df = st.session_state.clinical_data.get(pid)

    if df is None:
        st.info(
            "Upload the clinical observations before running prediction."
        )
        return

    st.write(
        "Run the trained BiLSTM using the most recent 24 observations."
    )

    if st.button(
        "Run Trained BiLSTM Model",
        type="primary",
        use_container_width=True,
        key=f"predict_{pid}"
    ):

        try:

            predictor = load_predictor()

            model_df = df[FEATURES].copy()

            result = predictor.predict(model_df)

            if not isinstance(result, dict):
                raise TypeError(
                    "The predictor did not return a dictionary."
                )

            score = result.get("model_score")

            if score is None:
                score = result.get("score")

            if score is None:
                score = result.get("probability")

            if score is None:
                raise ValueError(
                    "No model score was returned."
                )

            score = float(score)

            if not 0 <= score <= 1:
                raise ValueError(
                    "Model score must be between 0 and 1."
                )

            result["risk_level"] = classify_model_score(score)

            result["classification_note"] = (
                "Experimental raw BiLSTM score classification"
            )

            st.session_state.predictions[pid] = result

            st.success(
                "BiLSTM inference completed successfully."
            )

        except Exception as exc:

            st.session_state.predictions.pop(pid, None)

            st.error(f"Prediction error: {exc}")

    # Display the saved prediction after the button interaction.
    result = st.session_state.predictions.get(pid)

    if result is None:
        st.info(
            "No prediction is available yet. Run the BiLSTM model."
        )
        return

    if not isinstance(result, dict):
        st.error("Unexpected prediction result format.")
        return

    try:

        score = result.get("model_score")

        if score is None:
            score = result.get("score")

        if score is None:
            score = result.get("probability")

        if score is None:
            st.error("The model did not return a prediction score.")
            st.json(result)
            return

        score = float(score)

        if not 0 <= score <= 1:
            raise ValueError("Score must be between 0 and 1.")

        threshold = float(result.get("threshold", 0.75))
        risk_level = classify_model_score(score)

        st.divider()
        st.subheader("BiLSTM Prediction Result")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Raw BiLSTM Score",
            f"{score * 100:.2f}%"
        )

        c2.metric(
            "Selected Threshold",
            f"{threshold * 100:.2f}%"
        )

        c3.metric(
            "Prediction Level",
            risk_level
        )

        st.progress(score)

        if risk_level == "Low":
            st.success("LOW MODEL SCORE LEVEL")
        elif risk_level == "Medium":
            st.warning("MEDIUM MODEL SCORE LEVEL")
        else:
            st.error("HIGH MODEL SCORE LEVEL")

        if score >= threshold:
            st.write(
                "Model threshold status: Above selected threshold."
            )
        else:
            st.write(
                "Model threshold status: Below selected threshold."
            )

        st.write(
            "Observations analyzed:",
            result.get("observations_used", "N/A")
        )

        st.warning(
            "Low, Medium and High are experimental classifications "
            "of the raw model score. They are not calibrated probabilities "
            "or clinically validated sepsis risk categories."
        )

    except (TypeError, ValueError) as exc:

        st.error(f"Invalid prediction score: {exc}")
        st.json(result)


# ============================================================
# LIVE WEBCAM MONITORING
# ============================================================

def camera_monitoring(pid):

    st.markdown(
        '<div class="step-title">3. Live Vision Monitoring</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Position one person's face in the camera. "
        "Keep the forehead and cheeks visible and maintain steady lighting."
    )

    st.info(
        "The webcam detects facial regions and extracts RGB signals. "
        "CHROM processing estimates heart rate experimentally. "
        "It does not directly measure blood pressure or oxygen saturation."
    )

    generation = st.session_state.recording_generation.get(pid, 0)

    camera_key = f"camera_{pid}_{generation}"

    ctx = webrtc_streamer(
        key=camera_key,
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=create_camera_factory(camera_key),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    processor = ctx.video_processor

    if processor is not None:
        CAMERA_PROCESSORS[camera_key] = processor

    processor = CAMERA_PROCESSORS.get(camera_key)

    if processor is not None:

        status = processor.get_status()

        st.subheader("Recording Status")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Frames Processed", status.get("frames", 0))
        c2.metric("Valid RGB Samples", status.get("valid_samples", 0))

        c3.metric(
            "Face Detected",
            "Yes" if status.get("face_detected") else "No"
        )

        c4.metric(
            "Recording Duration",
            f"{status.get('duration', 0):.1f} sec"
        )

        if status.get("error"):
            st.error(status["error"])

    st.divider()
    st.subheader("Recorded Webcam Analysis")

    st.write(
        "Stop the webcam recording first, then click the button below."
    )

    if st.button(
        "Process Recorded Webcam Values",
        type="primary",
        use_container_width=True,
        key=f"process_camera_{pid}_{generation}"
    ):

        processor = CAMERA_PROCESSORS.get(camera_key)

        if processor is None:

            st.error(
                "No recording processor is available. "
                "Start the webcam and record again."
            )

        else:

            samples = processor.get_samples()

            if not samples:

                st.error(
                    "No valid RGB samples were recorded. "
                    "Keep your face visible and try again."
                )

            else:

                try:

                    result = process_rgb_samples(samples)

                    st.session_state.vision_results[pid] = result
                    st.session_state.vision_samples[pid] = samples

                    st.success(
                        "Webcam recording processed successfully."
                    )

                except Exception as exc:
                    st.error(f"CHROM processing error: {exc}")

    # Display saved results.
    result = st.session_state.vision_results.get(pid)
    samples = st.session_state.vision_samples.get(pid)

    if result:

        st.divider()
        st.subheader("Extracted Webcam Measurements")

        c1, c2 = st.columns(2)

        c1.metric(
            "Recording Duration",
            f"{result['duration_seconds']:.2f} sec"
        )

        c2.metric(
            "Valid RGB Samples",
            result["valid_samples"]
        )

        regions = result.get("results", [])

        if regions:

            result_df = pd.DataFrame(regions)

            st.markdown("**Estimated Heart Rate by Facial Region**")

            st.dataframe(
                result_df,
                use_container_width=True,
                hide_index=True
            )

            if "estimated_heart_rate" in result_df.columns:

                fig, ax = plt.subplots(figsize=(9, 4))

                ax.bar(
                    result_df["region"].astype(str),
                    result_df["estimated_heart_rate"]
                )

                ax.set_title("Experimental CHROM Heart Rate")
                ax.set_ylabel("Estimated Heart Rate (BPM)")

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        if samples:

            rgb_df = pd.DataFrame(samples)

            st.subheader("Recorded Facial RGB Signals")

            st.caption(
                "These charts show recorded mean RGB intensities "
                "from each detected facial region."
            )

            for region in [
                "forehead",
                "left_cheek",
                "right_cheek"
            ]:

                st.markdown(
                    f"**{region.replace('_', ' ').title()}**"
                )

                columns = [
                    f"{region}_R",
                    f"{region}_G",
                    f"{region}_B"
                ]

                available = [
                    column for column in columns
                    if column in rgb_df.columns
                ]

                if available and "timestamp_seconds" in rgb_df.columns:

                    chart_df = rgb_df.set_index(
                        "timestamp_seconds"
                    )[available]

                    st.line_chart(chart_df)

            st.subheader("Recorded RGB Data Preview")

            st.dataframe(
                rgb_df.head(20),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Recorded RGB Measurements",
                data=rgb_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{pid}_webcam_rgb_recording.csv",
                mime="text/csv",
                key=f"download_rgb_{pid}_{generation}"
            )

        st.warning(
            "These heart-rate estimates are experimental and are "
            "not clinically validated. They are not used as inputs "
            "to the trained BiLSTM."
        )

    if st.button(
        "Start a Fresh Recording",
        key=f"fresh_{pid}_{generation}",
        use_container_width=True
    ):

        st.session_state.vision_results.pop(pid, None)
        st.session_state.vision_samples.pop(pid, None)

        CAMERA_PROCESSORS.pop(camera_key, None)

        st.session_state.recording_generation[pid] = generation + 1

        st.rerun()


# ============================================================
# CLINICAL TREND ANALYSIS
# ============================================================

def clinical_trend_analysis(clinical_df, pid):

    st.subheader("Patient Clinical Trend Analysis")

    trend_features = [
        "HR",
        "O2Sat",
        "Temp",
        "SBP",
        "MAP",
        "Resp",
        "Lactate",
        "WBC",
        "Creatinine",
        "Platelets",
        "Glucose"
    ]

    available = [
        feature for feature in trend_features
        if feature in clinical_df.columns
    ]

    rows = []

    for feature in available:

        values = pd.to_numeric(
            clinical_df[feature],
            errors="coerce"
        ).dropna()

        if len(values) == 0:
            continue

        first_value = float(values.iloc[0])
        latest_value = float(values.iloc[-1])
        change = latest_value - first_value

        if abs(change) < 1e-8:
            direction = "Unchanged"
        elif change > 0:
            direction = "Increased"
        else:
            direction = "Decreased"

        rows.append({
            "Feature": feature,
            "First Observation": round(first_value, 3),
            "Latest Observation": round(latest_value, 3),
            "Change": round(change, 3),
            "Observed Trend": direction
        })

    if rows:

        trend_df = pd.DataFrame(rows)

        st.dataframe(
            trend_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        trend_df = pd.DataFrame()

        st.info(
            "No numeric clinical observations are available."
        )

    graph_features = [
        feature for feature in [
            "HR",
            "O2Sat",
            "Temp",
            "SBP",
            "MAP",
            "Resp",
            "Lactate",
            "WBC"
        ]
        if feature in clinical_df.columns
    ]

    if graph_features:

        selected = st.multiselect(
            "Choose clinical measurements for the graph",
            graph_features,
            default=graph_features[:4],
            key=f"trend_graph_{pid}"
        )

        if selected:

            graph_df = clinical_df[selected].apply(
                pd.to_numeric,
                errors="coerce"
            )

            st.line_chart(graph_df)

    return trend_df


# ============================================================
# FINAL PATIENT REPORT
# ============================================================

def patient_report(pid):

    st.markdown(
        '<div class="step-title">5. Patient Report</div>',
        unsafe_allow_html=True
    )

    patient = st.session_state.patients[pid]

    clinical_df = st.session_state.clinical_data.get(pid)
    lab_df = st.session_state.lab_data.get(pid)
    prediction = st.session_state.predictions.get(pid)
    vision = st.session_state.vision_results.get(pid)
    vision_samples = st.session_state.vision_samples.get(pid)

    # --------------------------------------------------------
    # PATIENT DETAILS
    # --------------------------------------------------------

    st.subheader("Patient Information")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Patient Name", patient["name"])
    c2.metric("Patient ID", pid)
    c3.metric("Age", patient["age"])
    c4.metric("Gender", patient["gender"])

    st.write("Ward:", patient["ward"] or "Not provided")
    st.write("Admission Date:", patient["admission_date"])

    st.divider()

    # --------------------------------------------------------
    # SEPSIS MODEL OUTPUT
    # --------------------------------------------------------

    st.subheader("Sepsis Prediction Assessment")

    trend_df = pd.DataFrame()

    if prediction:

        score = prediction.get("model_score")

        if score is None:
            score = prediction.get("score")

        if score is None:
            score = prediction.get("probability")

        if score is not None:

            try:

                score = float(score)

                if not 0 <= score <= 1:
                    raise ValueError("Invalid stored model score.")

                threshold = float(
                    prediction.get("threshold", 0.75)
                )

                risk_level = classify_model_score(score)

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Raw BiLSTM Score",
                    f"{score * 100:.2f}%"
                )

                c2.metric(
                    "Selected Threshold",
                    f"{threshold * 100:.2f}%"
                )

                c3.metric(
                    "Prediction Level",
                    risk_level
                )

                st.progress(score)

                if risk_level == "Low":
                    st.success("LOW MODEL SCORE LEVEL")
                elif risk_level == "Medium":
                    st.warning("MEDIUM MODEL SCORE LEVEL")
                else:
                    st.error("HIGH MODEL SCORE LEVEL")

                if score >= threshold:
                    st.write(
                        "Threshold status: Above selected threshold."
                    )
                else:
                    st.write(
                        "Threshold status: Below selected threshold."
                    )

                st.write(
                    "Observations analyzed:",
                    prediction.get("observations_used", "N/A")
                )

                st.warning(
                    "This percentage is the raw BiLSTM model score, "
                    "not a calibrated probability of sepsis occurrence. "
                    "The Low, Medium and High labels are experimental "
                    "score categories, not clinically validated risk levels."
                )

            except (TypeError, ValueError) as exc:
                st.error(f"Invalid stored prediction: {exc}")

        else:
            st.error(
                "The stored prediction does not contain a valid score."
            )

    else:

        st.info(
            "Run the BiLSTM model to generate a prediction for this patient."
        )

    st.divider()

    # --------------------------------------------------------
    # CLINICAL OBSERVATIONS
    # --------------------------------------------------------

    st.subheader("Clinical Observation Analysis")

    if clinical_df is not None and not clinical_df.empty:

        trend_df = clinical_trend_analysis(
            clinical_df,
            pid
        )

    else:

        st.info("No clinical observations have been uploaded.")

    st.divider()

    # --------------------------------------------------------
    # LABORATORY RESULTS
    # --------------------------------------------------------

    st.subheader("Laboratory Report Analysis")

    if lab_df is not None and not lab_df.empty:

        st.dataframe(
            lab_df,
            use_container_width=True,
            hide_index=True
        )

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.bar(
            lab_df["test_name"].astype(str),
            lab_df["value"]
        )

        ax.set_title("Patient Laboratory Measurements")
        ax.set_ylabel("Measured Value")
        ax.tick_params(axis="x", rotation=45)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info("No laboratory report has been uploaded.")

    st.divider()

    # --------------------------------------------------------
    # WEBCAM RESULTS
    # --------------------------------------------------------

    st.subheader("Vision Monitoring Results")

    if vision:

        c1, c2 = st.columns(2)

        c1.metric(
            "Recording Duration",
            f"{vision.get('duration_seconds', 0):.2f} sec"
        )

        c2.metric(
            "Valid RGB Samples",
            vision.get("valid_samples", 0)
        )

        vision_df = pd.DataFrame(
            vision.get("results", [])
        )

        if not vision_df.empty:

            st.dataframe(
                vision_df,
                use_container_width=True,
                hide_index=True
            )

            if "estimated_heart_rate" in vision_df.columns:

                fig, ax = plt.subplots(figsize=(8, 4))

                ax.bar(
                    vision_df["region"],
                    vision_df["estimated_heart_rate"]
                )

                ax.set_title("Experimental Facial Heart Rate")
                ax.set_ylabel("Estimated BPM")

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        if vision_samples:

            st.caption(
                f"{len(vision_samples)} RGB samples were saved "
                "for this patient's recording."
            )

    else:

        st.info("No processed webcam recording is available.")

    st.divider()

    # --------------------------------------------------------
    # PREDICTION EXPLANATION
    # --------------------------------------------------------

    st.subheader("Why Did the Model Produce This Output?")

    if prediction and clinical_df is not None:

        st.write(
            "The BiLSTM receives the patient's 39 clinical features "
            "over the most recent 24 observations. Its preprocessing "
            "also creates missingness indicators for these features."
        )

        st.write(
            "The clinical trend analysis displays actual changes "
            "in the patient's measurements. The laboratory table "
            "displays the uploaded test results."
        )

        st.write(
            "These measurements provide context for reviewing the "
            "model output, but they are not verified explanations "
            "of individual feature contributions."
        )

        st.warning(
            "The current trained inference implementation does not "
            "calculate feature attribution. Do not interpret the trend "
            "table as proof that a particular measurement caused the "
            "BiLSTM prediction."
        )

    else:

        st.info(
            "Upload clinical observations and run the BiLSTM "
            "to generate the patient-specific assessment."
        )

    st.divider()

    # --------------------------------------------------------
    # PATIENT SUMMARY
    # --------------------------------------------------------

    st.subheader("Patient Summary")

    report = {
        "Patient ID": pid,
        "Patient Name": patient["name"],
        "Age": patient["age"],
        "Gender": patient["gender"],
        "Ward": patient["ward"],
        "Admission Date": patient["admission_date"],
        "Clinical Observations": (
            len(clinical_df)
            if clinical_df is not None
            else 0
        ),
        "Laboratory Measurements": (
            len(lab_df)
            if lab_df is not None
            else 0
        )
    }

    if prediction:

        report["BiLSTM Output"] = str(prediction)

        score = prediction.get("model_score")

        if score is not None:

            report["Raw BiLSTM Model Score"] = (
                f"{float(score) * 100:.2f}%"
            )

            report["Score Interpretation"] = (
                "Raw model score, not calibrated sepsis probability"
            )

    if vision:

        report["Webcam Duration"] = (
            vision.get("duration_seconds")
        )

        report["Webcam Valid Samples"] = (
            vision.get("valid_samples")
        )

    report_df = pd.DataFrame([
        {
            "Field": key,
            "Value": str(value)
        }
        for key, value in report.items()
    ])

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # EXCEL EXPORT
    # --------------------------------------------------------

    st.subheader("Download Complete Patient Report")

    buffer = io.BytesIO()

    with pd.ExcelWriter(
        buffer,
        engine="openpyxl"
    ) as writer:

        report_df.to_excel(
            writer,
            sheet_name="Patient Summary",
            index=False
        )

        if clinical_df is not None:

            clinical_df.to_excel(
                writer,
                sheet_name="Clinical Observations",
                index=False
            )

        if lab_df is not None:

            lab_df.to_excel(
                writer,
                sheet_name="Laboratory Results",
                index=False
            )

        if not trend_df.empty:

            trend_df.to_excel(
                writer,
                sheet_name="Clinical Trends",
                index=False
            )

        if prediction:

            pd.DataFrame([
                {
                    "Output": key,
                    "Value": str(value)
                }
                for key, value in prediction.items()
            ]).to_excel(
                writer,
                sheet_name="BiLSTM Prediction",
                index=False
            )

        if vision:

            pd.DataFrame(
                vision.get("results", [])
            ).to_excel(
                writer,
                sheet_name="Vision Results",
                index=False
            )

        if vision_samples:

            pd.DataFrame(
                vision_samples
            ).to_excel(
                writer,
                sheet_name="Recorded RGB Data",
                index=False
            )

    st.download_button(
        "Download Complete Patient Report",
        data=buffer.getvalue(),
        file_name=f"{pid}_patient_report.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        use_container_width=True
    )


# ============================================================
# MAIN APPLICATION
# ============================================================

pid = patient_selection()

if pid is not None:

    patient = st.session_state.patients[pid]

    st.divider()
    st.subheader("Active Patient")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Patient Name", patient["name"])
    c2.metric("Patient ID", pid)
    c3.metric("Age", patient["age"])
    c4.metric("Gender", patient["gender"])

    st.divider()

    tabs = st.tabs([
        "Clinical Data",
        "Laboratory Reports",
        "Live Webcam",
        "BiLSTM Prediction",
        "Patient Report"
    ])

    with tabs[0]:
        clinical_upload(pid)

    with tabs[1]:
        laboratory_upload(pid)

    with tabs[2]:
        camera_monitoring(pid)

    with tabs[3]:
        clinical_prediction(pid)

    with tabs[4]:
        patient_report(pid)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Synthetic demonstration data only. Research prototype; "
    "not intended for clinical diagnosis or treatment decisions."
)
