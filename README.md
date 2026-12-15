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
│   ├── monitoring/
│   │   ├── __init__.py
│   │   └── metrics.py
│   │
│   ├── artifacts/
│   ├── data/
│   ├── features/
│   ├── visualization/
│   ├── models/
│   ├── evaluation/
│   └── mlflow/
│
├── app/
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── tests/
│   ├── __init__.py
│   ├── test_artifacts.py
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_monitoring.py
│   └── test_pipeline.py
│
├── helm/
│   └── loan-status/
│       ├── Chart.yaml
│       ├── values.yaml
│       └── templates/
│           ├── deployment.yaml
│           └── service.yaml
│
├── artifacts/
├── requirements.txt
├── requirements-dev.txt
├── Makefile
├── README.md
└── .gitignore

This is my file structure diagram.