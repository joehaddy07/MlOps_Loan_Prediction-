FILE STRUCTURE.
==============
oop-loan-status-prediction/
│
├── .github/
│   └── workflows/
│       └── oop-loan-project.yaml
│
├── data/
│   ├── raw/
│   │   └── loan_data.csv
│   └── processed/
│
├── notebooks/
│   └── loan-analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── pipeline.py
│   │
│   ├── artifacts/
│   │   ├── __init__.py
│   │   └── artifact_manager.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   └── load_data.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── preprocessing.py
│   │
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── visualize.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_model.py       # Abstract base model
│   │   ├── train.py            # Logistic Regression and SVM
│   │   └── predict.py          # Prediction module / SVM re-export
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluate.py
│   │
│   └── mlflow/
│       ├── __init__.py
│       └── tracking.py
│
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_pipeline.py
│   └── test_artifacts.py
│
├── artifacts/
│   ├── models/
│   │   ├── loan_model.joblib
│   │   └── preprocessor.joblib
│   │
│   ├── plots/
│   │   ├── confusion_matrix.png
│   │   ├── correlation_heatmap.png
│   │   ├── loan_status_distribution.png
│   │   └── feature_distributions.png
│   │
│   ├── reports/
│   │   └── classification_report.txt
│   │
│   ├── metrics/
│   │   └── metrics.json
│   │
│   └── predictions/
│       └── loan_predictions.csv
│
├── app/
│   │
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── helm/
│   └── loan-status/
│       ├── Chart.yaml
│       ├── values.yaml
│       └── templates/
│           ├── deployment.yaml
│           └── service.yaml
│
├── requirements.txt
├── requirements-dev.txt
├
├── Makefile
├── README.md
└── .gitignore

This is my file structure diagram.