# 🌦️ RainScope - Australian Weather Predictor

## Project Overview

RainScope is a machine learning web application designed to predict the probability of rain tomorrow based on weather conditions in Australia.

## Features

- Interactive interface with 21 weather input features.
- Missing value imputation using SimpleImputer.
- Numerical feature scaling using MinMaxScaler.
- Categorical feature encoding using OneHotEncoder.
- Weather prediction using Random Forest Classifier.
- Visualization of rain and no-rain probabilities.
- Input data validation.

## Dataset

Australian Weather Dataset (`weatherAUS.csv`).

## Technologies

- Python 3.12
- Scikit-learn 1.3.2
- Streamlit
- Pandas
- NumPy
- Joblib

## How to Run Locally

Use Python 3.12 and install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
streamlit run app.py
```

## Project Structure

```text
weather_prediction/
├── app.py
├── aussie_rain_tree.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

## Model

The application uses a pre-trained Random Forest model provided as part of the Data Science course.

Predictions are based on user-provided weather conditions, not live weather data.

## Deployment

Streamlit Community Cloud - deployment pending.

---

Created as part of a Machine Learning course project.
