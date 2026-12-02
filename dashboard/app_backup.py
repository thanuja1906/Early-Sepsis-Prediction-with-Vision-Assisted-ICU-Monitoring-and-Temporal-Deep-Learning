
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

# ------------------------------------------------------------
# Project setup
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import database
from backend.lab_report import import_lab_report
from backend.clinical_service import ClinicalMonitoringService
from vision.live_rppg import LiveRPPGProcessor, process_rgb_samples


st.set_page_config(
    page_title="ICU Insight | Sepsis Monitoring",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

database.initialize_database()


@st.cache_resource(show_spinner="Loading the trained clinical model...")
def load_clinical_service():
    return ClinicalMonitoringService()


# ------------------------------------------------------------
# Session state and navigation
# ------------------------------------------------------------

DEFAULT_STATE = {
    "active_patient_id": None,
    "latest_prediction": None,
    "latest_prediction_patient": None,
}

for key, default_value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_value

if "next_menu" in st.session_state:
    st.session_state["menu"] = st.session_state.pop("next_menu")


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --navy: #10243a;
        --navy-2: #183b5b;
        --blue: #2676c8;
        --blue-dark: #195da3;
        --ink: #172b43;
        --muted: #687b91;
        --line: #e4ebf3;
        --surface: #ffffff;
        --canvas: #f3f6fb;
        --teal: #0f9d91;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(38,118,200,.07), transparent 28%),
            var(--canvas);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(243, 246, 251, .88);
    }

    [data-testid="stAppViewContainer"] > .main .block-container {
        max-width: 1500px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243a 0%, #173b5c 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    [data-testid="stSidebar"] * {
        color: #eef5fc;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #b9c9d9;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,.16);
    }

    [data-testid="stSidebar"] .stRadio > label {
        color: #d8e7f5;
        font-weight: 700;
        letter-spacing: .08em;
        font-size: .72rem;
    }

    [data-testid="stSidebar"] .stRadio [role="radiogroup"] {
        gap: .28rem;
    }

    [data-testid="stSidebar"] .stRadio [role="radiogroup"] label {
        background: rgba(255,255,255,.035);
        border: 1px solid transparent;
        border-radius: 10px;
        padding: .52rem .68rem;
        transition: background .18s ease, border-color .18s ease;
    }

    [data-testid="stSidebar"] .stRadio [role="radiogroup"] label:hover {
        background: rgba(255,255,255,.10);
        border-color: rgba(255,255,255,.12);
    }

    [data-testid="stSidebar"] .stRadio [role="radiogroup"] label:has(input:checked) {
        background: rgba(67,153,231,.22);
        border-color: rgba(125,190,248,.42);
    }

    .main-header {
        padding: 1.1rem 1.35rem 1.25rem;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(215,226,239,.9);
        border-radius: 18px;
        background: linear-gradient(115deg, #ffffff 0%, #f7fbff 72%, #edf6ff 100%);
        box-shadow: 0 8px 24px rgba(26,54,84,.045);
    }

    .eyebrow {
        color: var(--blue-dark);
        font-size: .70rem;
        font-weight: 800;
        letter-spacing: .15em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }

    .main-title {
        color: var(--ink);
        font-size: clamp(1.65rem, 3vw, 2.15rem);
        line-height: 1.18;
        font-weight: 800;
        letter-spacing: -.035em;
        margin: 0;
    }

    .main-subtitle {
        color: var(--muted);
        margin-top: .48rem;
        font-size: .94rem;
        line-height: 1.55;
    }

    h2, h3 {
        color: var(--ink);
        letter-spacing: -.02em;
    }

    h3 {
        font-weight: 750;
    }

    .metric-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 1.05rem 1.15rem;
        min-height: 112px;
        box-shadow: 0 5px 18px rgba(23,43,67,.045);
        transition: transform .18s ease, box-shadow .18s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 9px 24px rgba(23,43,67,.075);
    }

    .metric-label {
        color: #71839a;
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .055em;
        text-transform: uppercase;
    }

    .metric-value {
        color: #173b5c;
        font-size: 1.65rem;
        line-height: 1.25;
        font-weight: 800;
        margin-top: .42rem;
        overflow-wrap: anywhere;
    }

    .metric-note {
        color: #8292a5;
        font-size: .76rem;
        margin-top: .25rem;
    }

    .info-panel {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 5px 18px rgba(23,43,67,.035);
        line-height: 1.65;
    }

    .small-muted {
        color: var(--muted);
        font-size: .84rem;
    }

    div[data-testid="stForm"] {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1.2rem 1.3rem;
        box-shadow: 0 5px 18px rgba(23,43,67,.035);
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stTextArea"] textarea {
        border-radius: 9px;
    }

    [data-testid="stWidgetLabel"] p {
        color: #334b64;
        font-weight: 650;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 10px;
        min-height: 2.55rem;
        font-weight: 700;
        transition: transform .15s ease, box-shadow .15s ease;
    }

    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #2676c8, #195da3);
        border: 0;
        color: white;
        box-shadow: 0 4px 12px rgba(38,118,200,.18);
    }

    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1f69b7, #144f8d);
        border: 0;
        transform: translateY(-1px);
        box-shadow: 0 7px 16px rgba(38,118,200,.24);
    }

    div.stButton > button:not([kind="primary"]):hover {
        border-color: #8db8e3;
        color: var(--blue-dark);
    }

    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 13px;
        padding: .8rem 1rem;
        box-shadow: 0 4px 14px rgba(23,43,67,.035);
    }

    [data-testid="stMetricLabel"] {
        color: #71839a;
        font-weight: 650;
    }

    [data-testid="stMetricValue"] {
        color: #173b5c;
        font-weight: 800;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
        background: #fff;
    }

    [data-testid="stTabs"] [role="tablist"] {
        gap: .35rem;
        border-bottom: 1px solid var(--line);
    }

    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 9px 9px 0 0;
        padding: .65rem .9rem;
        font-weight: 650;
    }

    [data-testid="stExpander"] {
        background: rgba(255,255,255,.82);
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    [data-testid="stAlert"] {
        border-radius: 11px;
    }

    [data-testid="stFileUploader"] section {
        background: #fff;
        border: 1px dashed #9bb9d8;
        border-radius: 13px;
    }

    [data-testid="stVideo"] {
        border-radius: 14px;
        overflow: hidden;
    }

    hr {
        border-color: var(--line);
        margin-top: 1.25rem;
        margin-bottom: 1.25rem;
    }

    .stCaption, [data-testid="stCaptionContainer"] {
        color: #7a8ba0;
    }

    @media (max-width: 768px) {
        [data-testid="stAppViewContainer"] > .main .block-container {
            padding: 1rem .8rem 2rem;
        }
        .main-header {
            padding: 1rem;
        }
        .metric-card {
            min-height: 95px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

VITAL_FEATURES = [
    "HR", "O2Sat", "Temp", "SBP",
    "MAP", "DBP", "Resp", "FiO2"
]

VITAL_UNITS = {
    "HR": "beats/min",
    "O2Sat": "%",
    "Temp": "°C",
    "SBP": "mmHg",
    "MAP": "mmHg",
    "DBP": "mmHg",
    "Resp": "breaths/min",
    "FiO2": "fraction or % (match source data)",
}


def generate_patient_id():
    return f"PAT-{uuid4().hex[:8].upper()}"


def get_patients():
    return [dict(p) for p in database.list_patients()]


def get_measurements(patient_id):
    return [
        dict(row)
        for row in database.get_clinical_measurements(patient_id)
    ]


def get_patient_by_id(patient_id):
    for patient in get_patients():
        if patient.get("patient_id") == patient_id:
            return patient
    return None


def patient_selector(patients, key="patient_selector"):
    options = {
        f'{p.get("patient_id", "")} · {p.get("name", "Unnamed")}':
        p.get("patient_id")
        for p in patients
    }

    labels = list(options.keys())

    active_id = st.session_state.get("active_patient_id")
    default_index = 0

    for index, label in enumerate(labels):
        if options[label] == active_id:
            default_index = index
            break

    selected_label = st.selectbox(
        "Select patient",
        labels,
        index=default_index,
        key=key,
    )

    selected_id = options[selected_label]
    st.session_state["active_patient_id"] = selected_id

    return selected_id


def page_heading(title, subtitle):
    st.markdown(
        f"""
        <div class="main-header">
            <div class="eyebrow">ICU INSIGHT · RESEARCH PROTOTYPE</div>
            <div class="main-title">{title}</div>
            <div class="main-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_measurement_trends(records):
    if not records:
        st.info("No clinical measurements have been recorded for this patient.")
        return

    frame = pd.DataFrame(records)

    required = {"feature_name", "value", "recorded_at"}

    if not required.issubset(frame.columns):
        st.dataframe(frame, use_container_width=True, hide_index=True)
        return

    frame["recorded_at"] = pd.to_datetime(
        frame["recorded_at"],
        errors="coerce",
        utc=True,
    )

    frame["value"] = pd.to_numeric(
        frame["value"],
        errors="coerce",
    )

    frame = frame.dropna(subset=["recorded_at", "value"])

    available = sorted(
        frame["feature_name"].dropna().unique().tolist()
    )

    if not available:
        st.info("No numeric measurement values are available.")
        return

    preferred = [
        name for name in
        ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
        if name in available
    ]

    chosen = st.selectbox(
        "Choose a measurement trend",
        preferred or available,
    )

    chart_data = (
        frame[frame["feature_name"] == chosen]
        .sort_values("recorded_at")
        .set_index("recorded_at")[["value"]]
    )

    st.line_chart(chart_data, use_container_width=True)

    st.caption(
        f"Showing recorded values for {chosen}. "
        "Units depend on the source data."
    )


def show_prediction_result(result):
    score = float(result.get("model_score", 0.0))
    threshold = float(result.get("threshold", 0.88))

    percentage = result.get(
        "model_score_percentage",
        round(score * 100, 2),
    )

    status = result.get("status", "Not specified")
    observations = result.get("observations_used", "Unknown")

    st.markdown("### Clinical model result")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Model score", f"{percentage}%")

    with c2:
        st.metric("Selected threshold", f"{threshold:.2f}")

    with c3:
        st.metric("Hourly observations used", observations)

    st.write("Model status:", status)

    if score >= threshold:
        st.warning("The model score is above the selected threshold.")
    else:
        st.success("The model score is below the selected threshold.")

    st.progress(max(0.0, min(1.0, score)))

    st.caption(
        "This is an uncalibrated model score, not a clinical probability "
        "or diagnosis. The threshold is experimental and is not a "
        "clinically approved decision boundary."
    )


def show_patient_measurements(patient_id):
    records = get_measurements(patient_id)

    if records:
        st.dataframe(
            pd.DataFrame(records),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No measurements have been recorded.")


def show_vision_records(patient_id):
    records = database.get_vision_observations(patient_id)

    if records:
        st.dataframe(
            pd.DataFrame([dict(row) for row in records]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No patient-specific vision observations have been saved.")


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="padding:.35rem .15rem .8rem;">
            <div style="font-size:1.35rem;font-weight:850;letter-spacing:-.04em;color:#ffffff;">
                🏥 ICU INSIGHT
            </div>
            <div style="font-size:.76rem;color:#b9c9d9;margin-top:.22rem;">
                SEPSIS MONITORING WORKSPACE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    menu = st.radio(
        "WORKSPACE",
        [
            "Patient Registration",
            "Patient Report",
            "Overview",
            "Patient Data",
            "Clinical Monitoring",
            "Laboratory Reports",
            "Sepsis Prediction",
            "Prediction History",
            "Vision Monitoring",
            "About",
        ],
        key="menu",
        label_visibility="visible",
    )

    st.divider()

    active_id = st.session_state.get("active_patient_id")

    if active_id:
        active_patient = get_patient_by_id(active_id)

        if active_patient:
            st.caption("ACTIVE PATIENT")
            st.write(active_patient.get("name"))
            st.caption(active_id)

    st.divider()
    st.caption("Research prototype · Not for clinical decision-making")


# ------------------------------------------------------------
# Patient registration
# ------------------------------------------------------------

if menu == "Patient Registration":
    page_heading(
        "Patient registration",
        "Register a patient to begin the monitoring workflow.",
    )

    st.markdown("### Patient information")

    with st.form("patient_registration_form"):
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input(
                "Patient name *",
                placeholder="Enter patient name",
            )

            age = st.number_input(
                "Age",
                min_value=0,
                max_value=120,
                value=30,
            )

            gender = st.selectbox(
                "Gender",
                ["Not specified", "Male", "Female"],
            )

        with col2:
            location = st.text_input(
                "Location",
                placeholder="Enter patient location",
            )

            st.caption(
                "Patient ID will be generated automatically."
            )

        with st.expander("Additional ICU information (optional)"):
            unit1 = st.selectbox(
                "ICU Unit 1",
                ["Unknown", "0", "1"],
            )

            unit2 = st.selectbox(
                "ICU Unit 2",
                ["Unknown", "0", "1"],
            )

            hosp_text = st.text_input(
                "HospAdmTime",
                placeholder="Source dataset value",
                help="Use the actual source value. Do not enter zero unless zero is correct.",
            )

            icu_time = st.text_input(
                "ICU admission timestamp",
                placeholder="2026-12-01T08:00:00+00:00",
                help=(
                    "Required for clinical prediction. "
                    "Use an ISO timestamp with timezone."
                ),
            )

        submitted = st.form_submit_button(
            "Save patient and continue",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not name.strip():
            st.error("Please enter the patient's name.")
        else:
            try:
                hosp_value = (
                    float(hosp_text)
                    if hosp_text.strip()
                    else None
                )

                if icu_time.strip():
                    timestamp = pd.to_datetime(
                        icu_time,
                        utc=True,
                        errors="raise",
                    ).isoformat()
                else:
                    timestamp = None

                patient_id = generate_patient_id()

                database.create_patient(
                    patient_id=patient_id,
                    name=name.strip(),
                    age=float(age),
                    gender=(
                        gender
                        if gender != "Not specified"
                        else None
                    ),
                    location=location.strip() or None,
                    unit1=(
                        float(unit1)
                        if unit1 != "Unknown"
                        else None
                    ),
                    unit2=(
                        float(unit2)
                        if unit2 != "Unknown"
                        else None
                    ),
                    hosp_adm_time=hosp_value,
                    icu_admission_at=timestamp,
                )

                st.session_state["active_patient_id"] = patient_id
                st.session_state["latest_prediction"] = None
                st.session_state["latest_prediction_patient"] = None

                st.success(
                    f"Patient registered successfully. ID: {patient_id}"
                )

                st.session_state["next_menu"] = "Laboratory Reports"
                st.rerun()

            except Exception as error:
                st.error(f"Patient registration failed: {error}")


# ------------------------------------------------------------
# Patient report
# ------------------------------------------------------------

elif menu == "Patient Report":
    page_heading(
        "Patient report",
        "Review patient information and the available monitoring results.",
    )

    patients = get_patients()

    if not patients:
        st.info("Register a patient to generate a patient report.")
    else:
        patient_id = patient_selector(
            patients,
            "report_patient",
        )

        patient = get_patient_by_id(patient_id)

        if patient:
            st.markdown("### Patient information")

            c1, c2, c3 = st.columns(3)

            with c1:
                metric_card(
                    "Patient name",
                    patient.get("name") or "Not provided",
                    patient_id,
                )

            with c2:
                metric_card(
                    "Age",
                    patient.get("age")
                    if patient.get("age") is not None
                    else "Not provided",
                    "Years",
                )

            with c3:
                metric_card(
                    "Gender",
                    patient.get("gender") or "Not specified",
                    patient.get("location") or "Location not provided",
                )

            st.divider()

            st.markdown("### Laboratory and clinical measurements")

            records = get_measurements(patient_id)

            if records:
                measurement_frame = pd.DataFrame(records)

                if "measurement_type" in measurement_frame.columns:
                    lab_records = measurement_frame[
                        measurement_frame["measurement_type"] == "lab"
                    ]

                    vital_records = measurement_frame[
                        measurement_frame["measurement_type"] == "vital"
                    ]

                    tab1, tab2, tab3 = st.tabs(
                        ["All measurements", "Laboratory results", "Vital signs"]
                    )

                    with tab1:
                        st.dataframe(
                            measurement_frame,
                            use_container_width=True,
                            hide_index=True,
                        )

                    with tab2:
                        if not lab_records.empty:
                            st.dataframe(
                                lab_records,
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.info("No laboratory measurements imported.")

                    with tab3:
                        if not vital_records.empty:
                            st.dataframe(
                                vital_records,
                                use_container_width=True,
                                hide_index=True,
                            )
                        else:
                            st.info("No vital signs recorded.")
                else:
                    st.dataframe(
                        measurement_frame,
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.info("No measurements available for this patient.")

            st.divider()

            st.markdown("### Clinical model result")

            if (
                st.session_state.get("latest_prediction")
                and st.session_state.get("latest_prediction_patient") == patient_id
            ):
                show_prediction_result(
                    st.session_state["latest_prediction"]
                )
            else:
                history = database.get_clinical_predictions(patient_id)

                if history:
                    st.dataframe(
                        pd.DataFrame([dict(row) for row in history]),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info(
                        "No clinical model prediction has been generated "
                        "for this patient."
                    )

            st.divider()

            st.markdown("### Vision monitoring")
            show_vision_records(patient_id)

            st.warning(
                "Clinical model scores and camera-derived measurements "
                "are separate research outputs. They are not combined "
                "into a single sepsis risk score."
            )


# ------------------------------------------------------------
# Overview
# ------------------------------------------------------------

elif menu == "Overview":
    page_heading(
        "Monitoring overview",
        "A unified view of registered patients and system components.",
    )

    patients = get_patients()

    model_path = (
        PROJECT_ROOT
        / "saved_models"
        / "best_bilstm_corrected78.pth"
    )

    model_available = model_path.exists()

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "Registered patients",
            len(patients),
            "Patient records in local database",
        )

    with c2:
        metric_card(
            "Clinical model",
            "Available" if model_available else "Not found",
            "Loaded when prediction is requested",
        )

    with c3:
        metric_card(
            "Vision monitoring",
            "Experimental",
            "Separate from clinical prediction",
        )

    st.write("")

    left, right = st.columns([1.45, 1])

    with left:
        st.markdown("### Patient registry")

        if patients:
            patient_frame = pd.DataFrame(
                [
                    {
                        "Patient ID": p.get("patient_id"),
                        "Name": p.get("name"),
                        "Age": p.get("age"),
                        "Gender": p.get("gender"),
                        "Location": p.get("location"),
                    }
                    for p in patients
                ]
            )

            st.dataframe(
                patient_frame,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No patient records yet.")

    with right:
        st.markdown("### System components")

        st.markdown(
            """
            <div class="info-panel">
                <b>Clinical prediction</b><br>
                <span class="small-muted">
                Trained BiLSTM · 78 input features · 24-hour sequence
                </span>
                <hr>
                <b>Patient database</b><br>
                <span class="small-muted">
                SQLite patient and measurement records
                </span>
                <hr>
                <b>Vision module</b><br>
                <span class="small-muted">
                Experimental CHROM rPPG heart-rate estimation
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.warning(
        "Research prototype only. Model scores and webcam-derived "
        "measurements are not medical diagnoses."
    )


# ------------------------------------------------------------
# Patient directory
# ------------------------------------------------------------

elif menu == "Patient Data":
    page_heading(
        "Patient directory",
        "View registered patient records.",
    )

    patients = get_patients()

    if patients:
        directory = pd.DataFrame(
            [
                {
                    "Patient ID": p.get("patient_id"),
                    "Name": p.get("name"),
                    "Age": p.get("age"),
                    "Gender": p.get("gender"),
                    "Location": p.get("location"),
                    "ICU admission": p.get("icu_admission_at"),
                }
                for p in patients
            ]
        )

        st.dataframe(
            directory,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No patient records have been created.")


# ------------------------------------------------------------
# Clinical monitoring
# ------------------------------------------------------------

elif menu == "Clinical Monitoring":
    page_heading(
        "Clinical monitoring",
        "Record vital signs and review patient measurement trends.",
    )

    patients = get_patients()

    if not patients:
        st.info("Register a patient before recording measurements.")
    else:
        patient_id = patient_selector(
            patients,
            "clinical_patient",
        )

        patient = get_patient_by_id(patient_id)

        st.write(
            f'**Selected patient:** {patient.get("name")} · `{patient_id}`'
        )

        st.markdown(
            '<div class="info-panel"><b>Record a clinical observation</b><br>'
            '<span class="small-muted">Choose the vital sign, enter its measured value, '
            'and provide the actual observation timestamp.</span></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        with st.form("vital_measurement_form"):
            c1, c2 = st.columns(2)

            with c1:
                feature = st.selectbox(
                    "Vital sign",
                    VITAL_FEATURES,
                )

                value = st.number_input(
                    "Measurement value",
                    value=0.0,
                    format="%.3f",
                )

            with c2:
                unit = st.text_input(
                    "Unit",
                    value=VITAL_UNITS.get(feature, ""),
                )

                recorded_at = st.text_input(
                    "Recorded timestamp (ISO format)",
                    placeholder="2026-12-01T09:00:00+00:00",
                )

            save_measurement = st.form_submit_button(
                "Save measurement",
                type="primary",
            )

        if save_measurement:
            try:
                if not recorded_at.strip():
                    st.error("A timestamp is required.")
                else:
                    timestamp = pd.to_datetime(
                        recorded_at,
                        utc=True,
                        errors="raise",
                    ).isoformat()

                    database.add_clinical_measurement(
                        patient_id=patient_id,
                        feature_name=feature,
                        value=float(value),
                        measurement_type="vital",
                        unit=unit.strip() or None,
                        recorded_at=timestamp,
                    )

                    st.success(f"{feature} measurement saved.")
                    st.rerun()

            except Exception as error:
                st.error(f"Could not save measurement: {error}")

        records = get_measurements(patient_id)

        st.markdown("### Patient measurement trends")
        display_measurement_trends(records)

        if records:
            with st.expander("View recorded measurements"):
                st.dataframe(
                    pd.DataFrame(records),
                    use_container_width=True,
                    hide_index=True,
                )


# ------------------------------------------------------------
# Laboratory reports
# ------------------------------------------------------------

elif menu == "Laboratory Reports":
    page_heading(
        "Laboratory reports",
        "Upload and import laboratory results for a registered patient.",
    )

    patients = get_patients()

    if not patients:
        st.info("Register a patient before importing a laboratory report.")
    else:
        patient_id = patient_selector(
            patients,
            "lab_patient",
        )

        patient = get_patient_by_id(patient_id)

        st.caption(
            f'Importing results for {patient.get("name")} · {patient_id}'
        )

        st.markdown(
            """
            <div class="info-panel">
                <b>Supported file formats</b><br>
                <span class="small-muted">CSV, XLSX and XLS</span>
                <br><br>
                <b>Expected columns</b><br>
                <span class="small-muted">
                test_name, value, unit, recorded_at
                </span>
                <br><br>
                <span class="small-muted">
                Only recognized model features are imported.
                The importer does not perform unit conversion or
                interpret clinical reference ranges.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Choose laboratory report",
            type=["csv", "xlsx", "xls"],
            key="lab_upload",
        )

        if uploaded_file:
            st.success(f"Selected file: {uploaded_file.name}")

            if st.button(
                "Import laboratory report",
                type="primary",
                use_container_width=True,
            ):
                temporary_path = None

                try:
                    suffix = Path(uploaded_file.name).suffix

                    with tempfile.NamedTemporaryFile(
                        suffix=suffix,
                        delete=False,
                    ) as temp_file:
                        temp_file.write(uploaded_file.getvalue())
                        temporary_path = temp_file.name

                    with st.spinner("Importing laboratory measurements..."):
                        result = import_lab_report(
                            patient_id,
                            temporary_path,
                        )

                    st.success(
                        f"Imported {result.get('imported_count', 0)} measurements."
                    )

                    st.write(
                        "Imported features:",
                        result.get("imported_features", []),
                    )

                    skipped = result.get("skipped_tests", [])

                    if skipped:
                        st.warning(
                            f"Skipped unsupported or unrecognized tests: {skipped}"
                        )

                    st.session_state["active_patient_id"] = patient_id

                    st.markdown("### Imported patient measurements")

                    all_records = get_measurements(patient_id)

                    if all_records:
                        frame = pd.DataFrame(all_records)

                        if "measurement_type" in frame.columns:
                            lab_frame = frame[
                                frame["measurement_type"] == "lab"
                            ]

                            if not lab_frame.empty:
                                st.dataframe(
                                    lab_frame,
                                    use_container_width=True,
                                    hide_index=True,
                                )
                            else:
                                st.info(
                                    "No laboratory records were returned "
                                    "after import."
                                )
                        else:
                            st.dataframe(
                                frame,
                                use_container_width=True,
                                hide_index=True,
                            )

                    st.info(
                        "Next, you can open Vision Monitoring or "
                        "Patient Report from the sidebar."
                    )

                except Exception as error:
                    st.error(
                        f"Could not import laboratory report: {error}"
                    )

                finally:
                    if temporary_path:
                        Path(temporary_path).unlink(missing_ok=True)

        st.divider()

        st.markdown("### Previously stored measurements")

        existing_records = get_measurements(patient_id)

        if existing_records:
            frame = pd.DataFrame(existing_records)

            if "measurement_type" in frame.columns:
                frame = frame[
                    frame["measurement_type"] == "lab"
                ]

            if not frame.empty:
                st.dataframe(
                    frame,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No stored laboratory measurements yet.")
        else:
            st.info("No stored measurements yet.")


# ------------------------------------------------------------
# Sepsis prediction
# ------------------------------------------------------------

elif menu == "Sepsis Prediction":
    page_heading(
        "Sepsis prediction",
        "Run the trained BiLSTM on stored clinical time-series data.",
    )

    patients = get_patients()

    if not patients:
        st.info("Register a patient before generating a prediction.")
    else:
        patient_id = patient_selector(
            patients,
            "prediction_patient",
        )

        patient = get_patient_by_id(patient_id)
        records = get_measurements(patient_id)

        timestamps = {
            r.get("recorded_at")
            for r in records
            if r.get("recorded_at")
        }

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "Stored measurements",
                len(records),
                "All stored clinical values",
            )

        with c2:
            metric_card(
                "Distinct timestamps",
                len(timestamps),
                "Not necessarily hourly intervals",
            )

        with c3:
            metric_card(
                "Required sequence",
                "Up to 24 hours",
                "Model input window",
            )

        if not patient.get("icu_admission_at"):
            st.warning(
                "This patient has no ICU admission timestamp. "
                "Update the patient registration information before "
                "attempting clinical prediction."
            )

        st.info(
            "The model constructs an hourly sequence from stored "
            "measurements. Use genuine, correctly timestamped clinical "
            "observations. A laboratory report alone is not sufficient "
            "to create a valid 24-hour clinical sequence."
        )

        if st.button(
            "Generate clinical model score",
            type="primary",
            use_container_width=True,
        ):
            try:
                with st.spinner(
                    "Preparing observations and running the BiLSTM..."
                ):
                    service = load_clinical_service()
                    result = service.predict_patient(patient_id)

                st.session_state["latest_prediction"] = result
                st.session_state["latest_prediction_patient"] = patient_id

                st.success("Clinical model inference completed.")

            except Exception as error:
                st.error(
                    f"Prediction could not be generated: {error}"
                )

                st.caption(
                    "Check the patient's ICU admission timestamp, "
                    "timestamped clinical observations, and model files."
                )

        if (
            st.session_state.get("latest_prediction")
            and st.session_state.get("latest_prediction_patient") == patient_id
        ):
            show_prediction_result(
                st.session_state["latest_prediction"]
            )


# ------------------------------------------------------------
# Prediction history
# ------------------------------------------------------------

elif menu == "Prediction History":
    page_heading(
        "Prediction history",
        "Review previously saved clinical model scores.",
    )

    patients = get_patients()

    if not patients:
        st.info("No patient records are available.")
    else:
        patient_id = patient_selector(
            patients,
            "history_patient",
        )

        history = database.get_clinical_predictions(patient_id)

        if history:
            history_frame = pd.DataFrame(
                [dict(row) for row in history]
            )

            st.metric(
                "Saved predictions",
                len(history_frame),
            )

            st.dataframe(
                history_frame,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No predictions have been saved for this patient.")


# ------------------------------------------------------------
# Live vision monitoring
# ------------------------------------------------------------

elif menu == "Vision Monitoring":
    page_heading(
        "Vision monitoring",
        "Capture webcam-based rPPG signals and estimate heart rate.",
    )

    patients = get_patients()

    if not patients:
        st.warning(
            "Register a patient before starting vision monitoring."
        )

    else:
        selected_patient_id = patient_selector(
            patients,
            "vision_patient",
        )

        patient = get_patient_by_id(selected_patient_id)

        st.caption(
            f"Selected patient: {patient.get('name')} · {selected_patient_id}"
        )

        st.warning(
            "Experimental research output only. Webcam-derived heart-rate "
            "estimates have not been clinically validated and are not inputs "
            "to the BiLSTM sepsis model."
        )

        st.markdown("### Live webcam recording")

        step1, step2, step3 = st.columns(3)
        with step1:
            st.markdown(
                '<div class="info-panel"><b>01 · Capture</b><br>'
                '<span class="small-muted">Allow camera access and keep your face visible.</span></div>',
                unsafe_allow_html=True,
            )
        with step2:
            st.markdown(
                '<div class="info-panel"><b>02 · Collect</b><br>'
                '<span class="small-muted">Remain still while RGB samples are collected.</span></div>',
                unsafe_allow_html=True,
            )
        with step3:
            st.markdown(
                '<div class="info-panel"><b>03 · Process</b><br>'
                '<span class="small-muted">Run CHROM to calculate regional HR estimates.</span></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        st.info(
            "Allow camera access when your browser asks. Keep your face "
            "inside the frame, remain still, and use steady lighting. "
            "Record for at least 30 seconds; approximately 60 seconds "
            "is recommended."
        )

        version_key = (
            f"rppg_recording_version_{selected_patient_id}"
        )

        if version_key not in st.session_state:
            st.session_state[version_key] = 1

        recording_version = st.session_state[version_key]

        if st.button(
            "Start a fresh recording",
            key=f"fresh_recording_{selected_patient_id}",
        ):
            st.session_state[version_key] += 1

            st.session_state.pop(
                f"live_results_{selected_patient_id}",
                None,
            )

            st.rerun()

        ctx = webrtc_streamer(
            key=(
                f"live_rppg_{selected_patient_id}_"
                f"{recording_version}"
            ),
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=LiveRPPGProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False,
            },
            rtc_configuration={
                "iceServers": [
                    {
                        "urls": [
                            "stun:stun.l.google.com:19302"
                        ]
                    }
                ]
            },
            async_processing=True,
        )

        processor = ctx.video_processor

        if processor is not None:
            status = processor.get_status()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Frames processed",
                    status.get("frames", 0),
                )

            with col2:
                st.metric(
                    "Valid RGB samples",
                    status.get("valid_samples", 0),
                )

            with col3:
                st.metric(
                    "Recording duration",
                    f"{status.get('duration', 0):.1f} sec",
                )

            if status.get("face_detected"):
                st.success(
                    "Face detected. Continue recording."
                )
            else:
                st.info(
                    "Waiting for a face to be detected. "
                    "Position your face clearly in the camera."
                )

            st.markdown("### Process recording")

            if st.button(
                "Process current recording",
                type="primary",
                key=(
                    f"process_rppg_{selected_patient_id}_"
                    f"{recording_version}"
                ),
            ):
                try:
                    samples = processor.get_samples()

                    if not samples:
                        st.error(
                            "No webcam samples have been collected yet."
                        )
                    else:
                        with st.spinner(
                            "Processing RGB signals using CHROM..."
                        ):
                            output = process_rgb_samples(samples)

                        saved_key = (
                            f"rppg_saved_signature_"
                            f"{selected_patient_id}_"
                            f"{recording_version}"
                        )

                        signature = (
                            len(samples),
                            samples[-1].get("timestamp"),
                        )

                        # Prevent the same recording from being
                        # inserted repeatedly on subsequent reruns.
                        if st.session_state.get(saved_key) != signature:
                            for result in output["results"]:
                                database.add_vision_observation(
                                    patient_id=selected_patient_id,
                                    estimated_heart_rate=(
                                        result["estimated_heart_rate"]
                                    ),
                                    region=result["region"],
                                    signal_quality_note=(
                                        result["signal_quality_note"]
                                    ),
                                )

                            st.session_state[saved_key] = signature

                        st.session_state[
                            f"live_results_{selected_patient_id}"
                        ] = output

                        st.success(
                            "Recording processed and patient-specific "
                            "vision observations saved."
                        )

                except ValueError as error:
                    st.error(str(error))

                except Exception as error:
                    st.error(
                        f"Could not process or save the recording: {error}"
                    )

        else:
            st.info(
                "Start the webcam using the video control above. "
                "The browser may ask for camera permission."
            )

        # Display latest live result.
        latest_output = st.session_state.get(
            f"live_results_{selected_patient_id}"
        )

        if latest_output:
            st.divider()
            st.markdown("### Latest live heart-rate estimates")

            st.metric(
                "Recording duration",
                f"{latest_output['duration_seconds']} seconds",
            )

            st.metric(
                "Valid collected samples",
                latest_output["valid_samples"],
            )

            result_frame = pd.DataFrame(
                latest_output["results"]
            )

            st.dataframe(
                result_frame,
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "These are experimental CHROM estimates from separate "
                "facial regions. They are not a diagnosis or a validated "
                "clinical measurement."
            )

        st.divider()

        st.markdown("### Saved patient-specific vision observations")

        show_vision_records(selected_patient_id)

        with st.expander("Historical processed results"):
            result_file = (
                PROJECT_ROOT
                / "vision"
                / "data"
                / "chrom_heart_rate_results.csv"
            )

            quality_file = (
                PROJECT_ROOT
                / "vision"
                / "data"
                / "rppg_quality_summary.csv"
            )

            if result_file.exists():
                st.markdown("**Previous heart-rate results**")

                st.dataframe(
                    pd.read_csv(result_file),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info(
                    "No historical processed heart-rate results were found."
                )

            if quality_file.exists():
                st.markdown("**Previous signal quality summary**")

                st.dataframe(
                    pd.read_csv(quality_file),
                    use_container_width=True,
                    hide_index=True,
                )


# ------------------------------------------------------------
# About
# ------------------------------------------------------------

elif menu == "About":
    page_heading(
        "About the project",
        "Early Sepsis Prediction with Vision-Assisted ICU Monitoring "
        "and Temporal Deep Learning.",
    )

    st.markdown(
        """
        <div class="info-panel">
            <h3 style="color:#18334f;">Clinical time-series module</h3>
            <p>
            A trained BiLSTM processes up to 24 hourly observations
            using 39 clinical features and 39 missingness indicators.
            </p>

            <h3 style="color:#18334f;">Vision monitoring module</h3>
            <p>
            OpenCV, MediaPipe and CHROM-based rPPG processing are used
            in a separate experimental workflow to estimate heart rate
            from facial video.
            </p>

            <h3 style="color:#18334f;">Patient monitoring</h3>
            <p>
            Patient registration, laboratory measurement import,
            clinical observations and available monitoring results
            are organized in a single patient workflow.
            </p>

            <h3 style="color:#18334f;">Important limitation</h3>
            <p>
            The clinical model score is not a calibrated probability
            or diagnosis. The webcam module is experimental and is
            not fused with the clinical model. This application is
            a research prototype, not a clinical decision-support device.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
