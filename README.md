# ⚙️ Predictive Maintenance System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-189AB4?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-0.45-9C27B0?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-00CC44?style=for-the-badge)

**AI-Powered Machine Health Intelligence · Real-Time Failure Prevention**

[🚀 Quick Start](#-quick-start) • [📁 Project Structure](#-project-structure) • [📊 Dataset](#-dataset) • [🧠 Models](#-ml-models) • [📸 Dashboard](#-dashboard-pages)

</div>

---

## 🎯 Overview

A **complete, industry-grade Predictive Maintenance System** that uses the AI4I 2020 dataset to predict machine failures before they happen. Features a premium dark-theme Streamlit dashboard with real-time inference, SHAP explainability, RUL estimation, and cost-savings analysis.

### Key Capabilities

| Feature | Description |
|---------|-------------|
| 🔮 **Failure Prediction** | Real-time ML inference with 10 trained models |
| 🩺 **Health Monitoring** | Gauge-based health score + Remaining Useful Life |
| 🧠 **Explainable AI** | SHAP global + local explanations (waterfall, beeswarm) |
| 💰 **Cost Analysis** | ROI, savings, downtime reduction estimation |
| 📅 **Maintenance Scheduling** | Priority-sorted maintenance calendar |
| 📊 **Full EDA** | Correlation, outliers, distributions, pairplots |
| 📄 **PDF Reports** | Downloadable evaluation + cost reports |

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Legit-5/Predictive_Maintenance_System.git
cd Predictive_Maintenance_System
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Dataset Path
Edit `config.yaml` → set `dataset.data_dir` to your dataset folder:
```yaml
dataset:
  data_dir: "D:/Predictive Maintenance Dataset"  # ← your path here
```

### 5. Launch Dashboard
```bash
streamlit run app.py
```

The app will **automatically detect** the dataset CSV in the configured folder — no hardcoded filenames!

---

## 📁 Project Structure

```
Predictive_Maintenance_System/
│
├── app.py                      # 🚀 Main Streamlit application (11 pages)
├── config.yaml                 # ⚙️  Master configuration
├── requirements.txt            # 📦 Python dependencies
├── README.md                   # 📖 This file
├── .gitignore
│
├── src/                        # 🧠 Core ML modules
│   ├── __init__.py
│   ├── utils.py                # Config, logging, dataset detection
│   ├── preprocessing.py        # Cleaning, encoding, SMOTE pipeline
│   ├── feature_engineering.py  # 13+ engineered features + RUL
│   ├── train.py                # 10 models, comparison, best selection
│   ├── predict.py              # Single + batch inference, history
│   └── evaluation.py          # Metrics, SHAP, cost analysis, PDF
│
├── dashboard/                  # 🎨 UI components
│   ├── __init__.py
│   └── components.py           # Reusable charts, cards, CSS
│
├── data/                       # 💾 Local dataset cache (auto-created)
├── saved_models/               # 🤖 Trained model artifacts (auto-saved)
├── reports/                    # 📊 Generated reports & logs
├── assets/                     # 🖼️  Static assets
├── models/                     # 📐 Model architecture docs
└── notebooks/                  # 📓 Jupyter notebooks
```

---

## 📊 Dataset

**AI4I 2020 Predictive Maintenance Dataset** — UCI Machine Learning Repository

| Property | Value |
|----------|-------|
| Records | 10,000 |
| Features | 14 |
| Target | Machine failure (binary) |
| Class Imbalance | ~3.4% failures |
| Machine Types | L (Low), M (Medium), H (High) |

### Raw Features
| Feature | Description | Unit |
|---------|-------------|------|
| Air temperature | Ambient temperature | K |
| Process temperature | Process temperature | K |
| Rotational speed | Spindle speed | rpm |
| Torque | Applied torque | Nm |
| Tool wear | Cumulative tool usage | min |

---

## 🧬 Engineered Features (13+)

| Feature | Formula | Insight |
|---------|---------|---------|
| `Temp_Difference` | Process T − Air T | Heat buildup risk |
| `Rotational_Stress_Index` | Torque × RPM / 9549 | Mechanical power (kW) |
| `Power_Usage_Score` | Torque × RPM / 9549 | Energy perspective |
| `Wear_Index` | Tool wear × Torque | Wear under high load |
| `Process_Load` | ΔT × Torque | Combined thermal + mechanical stress |
| `Thermal_Efficiency` | Air T / Process T | Cooling ratio |
| `Mechanical_Load` | RPM² × Torque / 1M | Inertia proxy |
| `Normalized_Torque` | Torque / RPM | Load per unit speed |
| `Operational_Stress_Score` | Normalised composite | Overall stress [0-1] |
| `Machine_Health_Score` | Weighted degradation | Health [0-1] |
| `RPM_Torque_Interaction` | RPM × Torque / 1M | Interaction effect |
| `Tool_Wear_Squared` | wear² | Non-linear degradation |
| `Speed_Wear_Ratio` | RPM / (wear + 1) | Wear-adjusted speed |

---

## 🧠 ML Models

| Model | Type |
|-------|------|
| Logistic Regression | Linear |
| Decision Tree | Tree |
| **Random Forest** | Ensemble |
| **Gradient Boosting** | Boosting |
| **XGBoost** | Boosting |
| **LightGBM** | Boosting |
| **CatBoost** | Boosting |
| SVM (RBF) | Kernel |
| KNN | Instance-based |
| Extra Trees | Ensemble |

All models are evaluated on: Accuracy, Precision, Recall, **F1 Score**, **ROC AUC**, Cross-Val Score, Training Time, Prediction Time.

**Best model is auto-selected** by F1 Score and saved to `saved_models/`.

---

## 📸 Dashboard Pages

| # | Page | Description |
|---|------|-------------|
| 🏠 | **Home** | System KPIs, health gauge, failure distribution |
| 📊 | **Dataset Overview** | Schema, missing values, class distribution |
| 🔍 | **EDA** | Correlations, distributions, boxplots, scatter, outliers |
| ⚙️  | **Machine Health** | Per-machine gauge, RUL, status breakdown |
| 🔮 | **Failure Prediction** | Real-time inference form with risk assessment |
| 📅 | **Maintenance Schedule** | Priority-sorted, filterable maintenance calendar |
| 💰 | **Cost Analysis** | ROI, savings, downtime reduction charts |
| 🏆 | **Model Performance** | ROC, PR, confusion matrix, feature importance, radar |
| 🧠 | **Explainable AI** | SHAP beeswarm (global) + waterfall (local) |
| 📜 | **Prediction History** | Browse & export past predictions |
| ℹ️  | **About** | Project info & tech stack |

---

## ⚙️ Configuration (`config.yaml`)

All settings are centralised in `config.yaml`:

```yaml
dataset:
  data_dir: "D:/Predictive Maintenance Dataset"  # Auto-detected
  target_column: "Machine failure"

preprocessing:
  test_size: 0.2
  scaler: "StandardScaler"
  handle_imbalance: true
  imbalance_strategy: "SMOTE"

training:
  cv_folds: 5
  scoring_metric: "f1"

cost_analysis:
  cost_per_failure: 50000       # USD
  cost_per_maintenance: 5000    # USD
  downtime_hours_per_failure: 24
```

---

## 📈 Expected Results

| Metric | Typical Value |
|--------|--------------|
| Best Model | Random Forest / XGBoost / LightGBM |
| F1 Score | 0.90+ |
| ROC AUC | 0.98+ |
| Precision | 0.92+ |
| Recall | 0.89+ |

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

<div align="center">
Built with ❤️ · Powered by Python & Streamlit · AI4I 2020 Dataset
</div>
