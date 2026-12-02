# Early Sepsis Prediction with Vision-Assisted ICU Monitoring and Temporal Deep Learning

## Overview

This project focuses on developing an early sepsis prediction system using clinical time-series data and vision-assisted physiological monitoring.

It combines a Bidirectional LSTM (BiLSTM) deep learning model for analyzing sequential ICU observations with a webcam-based remote photoplethysmography (rPPG) module for experimental heart-rate estimation.

The application provides a Streamlit dashboard for patient registration, clinical data upload, laboratory report analysis, model inference, vision monitoring, and patient-specific reporting.

## Key Features

- **Patient Management:** Register and manage individual patient records.
- **Clinical Data Processing:** Upload and process hourly ICU observations.
- **Laboratory Report Analysis:** Import laboratory test results from CSV or Excel files.
- **Sepsis Prediction:** Use a trained BiLSTM model to analyze clinical time-series data.
- **Vision-Assisted Monitoring:** Detect facial regions and process RGB signals using rPPG techniques.
- **Trend Analysis:** Visualize available clinical observations over time.
- **Patient Reports:** Generate patient-specific reports and export results.

## System Architecture

```text
Patient Registration
        |
        v
Clinical Data Upload ----> Laboratory Report Upload
        |                            |
        v                            v
Clinical Preprocessing       Laboratory Data Processing
        |
        v
BiLSTM Deep Learning Model
        |
        v
Sepsis Prediction Score
        |
        v
Patient-Specific Dashboard
        |
        +------> Vision-Assisted rPPG Monitoring
        |
        +------> Clinical Trend Analysis
        |
        +------> Patient Report Generation
```

## Technologies Used

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, BiLSTM |
| Data Processing | NumPy, Pandas, SciPy |
| Machine Learning | Scikit-learn |
| Computer Vision | OpenCV, MediaPipe |
| Vision-Based Monitoring | RGB Signal Processing, CHROM, rPPG |
| Dashboard | Streamlit |
| Real-Time Video | Streamlit-WebRTC |
| Visualization | Matplotlib, Plotly |
| Database | SQLite |
| Report Export | Pandas, OpenPyXL |

## Project Structure

```text
earlySepsisPrediction/
│
├── backend/
│   ├── clinical_inference.py
│   ├── clinical_service.py
│   ├── database.py
│   └── lab_report.py
│
├── dashboard/
│   ├── app.py
│   └── app_backup.py
│
├── evaluation/
│   ├── evaluate_model.py
│   ├── patient_level_evaluation.py
│   ├── threshold_analysis.py
│   └── results/
│
├── models/
│   ├── bilstm_model.py
│   ├── train.py
│   └── test_model.py
│
├── preprocessing/
│   ├── prepare_data.py
│   ├── sequence_dataset.py
│   └── split_data.py
│
├── vision/
│   ├── chrom_rppg.py
│   ├── live_rppg.py
│   ├── face_detection.py
│   └── skin_region_extraction.py
│
├── docs/
│   └── images/
│       ├── system-architecture.png
│       ├── patient-registration.png
│       ├── clinical-monitoring.png
│       ├── sepsis-prediction.png
│       ├── vision-monitoring.png
│       └── patient-report.png
│
├── .gitignore
└── README.md
```
## Application Screenshots

### 1. Patient Registration

Allows users to register a new patient by entering basic patient details and creating an individual patient record for monitoring.

\<p align="center">
&#x20; \<img src="docs/images/patient-registration.png" alt="Patient Registration" width="800">
\</p>

### 2. Clinical Monitoring

Displays patient-specific clinical observations and uploaded laboratory data for monitoring and further analysis.

\<p align="center">   \<img src="docs/images/clinical-monitoring.png" alt="Clinical Monitoring" width="800"> \</p>

### 3. Sepsis Prediction

Uses a trained BiLSTM model to analyze clinical time-series data and generate an experimental sepsis prediction score.

\<p align="center">   \<img src="docs/images/sepsis-prediction.png" alt="Sepsis Prediction" width="800"> \</p>

### 4. Vision-Assisted Monitoring

Uses webcam-based facial video processing and rPPG techniques to estimate heart rate as an additional patient-monitoring feature.

\<p align="center">   \<img src="docs/images/vision-monitoring.png" alt="Vision-Assisted Monitoring" width="800"> \</p>

### 5. Patient Report

Generates a patient-specific report summarizing available clinical observations, prediction results, and monitoring information.

\<p align="center">
&#x20; \<img src="docs/images/patient-report.png" alt="Patient Report" width="800">
\</p>

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/thanuja1906/Early-Sepsis-Prediction-with-Vision-Assisted-ICU-Monitoring-and-Temporal-Deep-Learning.git
```

### 2. Navigate to the project directory

```bash
cd Early-Sepsis-Prediction-with-Vision-Assisted-ICU-Monitoring-and-Temporal-Deep-Learning
```

### 3. Install dependencies

```bash
pip install numpy pandas scipy scikit-learn torch opencv-python mediapipe streamlit streamlit-webrtc matplotlib plotly openpyxl
```

### 4. Configure the trained model

Ensure the trained BiLSTM checkpoint and its required preprocessing configuration are available in the expected project paths before running inference.

### 5. Run the application

```bash
python -m streamlit run dashboard/app.py
```

The Streamlit application will open in your browser.

## Application Workflow

1. Register a new patient.
2. Enter the patient's clinical details.
3. Upload the patient's clinical observation data.
4. Upload the available laboratory report.
5. Run the BiLSTM prediction.
6. Perform webcam-based vision monitoring.
7. Review clinical trends and generated patient reports.

## Dataset

The model development uses the PhysioNet 2019 Sepsis Prediction Challenge dataset.

The dataset contains hourly ICU observations, including:

- Heart Rate (HR)
- Oxygen Saturation (O2Sat)
- Temperature (Temp)
- Systolic Blood Pressure (SBP)
- Mean Arterial Pressure (MAP)
- Respiratory Rate (Resp)
- Laboratory measurements and other clinical variables

Dataset access and redistribution are subject to the original dataset's terms and conditions.

## Important Limitations

- The model output is an experimental prediction score, not a calibrated probability of sepsis.
- The selected decision threshold is an experimental model setting.
- Webcam-based rPPG measurements are estimates and may be affected by lighting, movement, and camera quality.
- Vision-derived measurements are not currently validated as clinical inputs to the BiLSTM prediction model.
- This project is intended for academic research and demonstration, not clinical diagnosis or treatment decisions.

## Future Enhancements

- Improve model generalization and prediction performance.
- Expand real-time physiological signal monitoring.
- Improve clinical data integration.
- Enhance patient-specific visualization and reporting.
- Evaluate the system on additional independent datasets.

## Author

**Thanuja Apuri & Gajawada Chinmai**

B.Tech – Information Technology

GitHub: [thanuja1906 & Chinmai13](https://github.com/thanuja1906)

---

*Academic project focused on early sepsis prediction using temporal deep learning and vision-assisted monitoring.*