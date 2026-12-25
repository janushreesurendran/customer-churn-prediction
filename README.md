# Customer Churn Prediction

## 1. Project Overview

This project predicts whether a telecom customer is likely to leave (churn) the service using machine learning.

A Logistic Regression classification model is trained using customer information such as tenure, monthly charges, contract type, internet service, and payment method.

The trained model is deployed through a REST API using FastAPI and containerized using Docker.

## 2. Objectives

- Explore and understand customer churn data.
- Perform data cleaning and preprocessing.
- Identify factors associated with customer churn.
- Build a machine learning classification model.
- Evaluate model performance using classification metrics.
- Tune the classification probability threshold.
- Deploy the trained model using FastAPI.
- Containerize the application using Docker.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| API Development | FastAPI |
| API Server | Uvicorn |
| Data Validation | Pydantic |
| Containerization | Docker |
| Development Environment | Jupyter Notebook, VS Code |

## 4. Dataset

**Dataset:** IBM Telco Customer Churn

The dataset contains telecom customer information, including:

- Customer demographics
- Subscription details
- Internet and phone services
- Contract information
- Payment methods
- Monthly and total charges
- Customer churn status

**Target variable:** `Churn`

- `Yes` – Customer left the service.
- `No` – Customer continued the service.

The original dataset contains 7,043 records and 21 columns.

The `customerID` column was excluded from model training because it is an identifier rather than a meaningful predictive feature.

### Dataset Setup

The dataset is not included in this repository.

Download the IBM Telco Customer Churn dataset from Kaggle and place the CSV file in:

`data/customer_churn.csv`

## 5. Project Structure

```text
customer_churn_prediction/
│
├── backend/
│   └── app/
│       ├── main.py
│       └── schema.py
│
├── data/
│   └── customer_churn.csv
│
├── models/
│   └── customer_churn_model.joblib
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── train.py
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## 6. Machine Learning Workflow

### Step 1: Exploratory Data Analysis

- Examined dataset dimensions and data types.
- Analysed missing values and duplicate records.
- Studied the distribution of the target variable.
- Explored relationships between customer attributes and churn.
- Identified important patterns associated with customer churn.

### Step 2: Data Preprocessing

- Converted `TotalCharges` into numeric format.
- Handled 11 missing values by replacing them with zero. These records represented customers with zero tenure.
- Separated numerical and categorical features.
- Excluded the customer ID column.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.

### Step 3: Train-Test Split

The dataset was divided into:

- 80% training data
- 20% testing data

Stratified splitting was used to preserve the target class distribution.

### Step 4: Model Development

**Algorithm:** Logistic Regression

A Scikit-learn Pipeline and ColumnTransformer were used to combine preprocessing and model training.

This ensures that the same preprocessing steps are applied consistently during training and prediction.

### Step 5: Classification Threshold Tuning

The default classification threshold of 0.5 was evaluated.

A separate validation split from the training data was used to compare thresholds of 0.5, 0.4, and 0.3.

A threshold of **0.4** was selected based on validation F1-score.

The final model was trained using the full training dataset, and the test dataset was kept separate for final evaluation.

## 7. Model Evaluation

The final model was evaluated on the unseen test dataset using a threshold of 0.4.

| Metric | Score |
|---|---:|
| Accuracy | 77.71% |
| Precision (Churn = Yes) | 56.82% |
| Recall (Churn = Yes) | 66.84% |
| F1-Score (Churn = Yes) | 61.43% |
| ROC-AUC | 84.21% |

### Confusion Matrix

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 845 | 190 |
| Actual Yes | 124 | 250 |

### Interpretation

- The model correctly identified 250 customers who churned.
- It identified approximately 66.84% of actual churn cases.
- The ROC-AUC score of 84.21% indicates good ability to distinguish between churn and non-churn customers.
- The selected threshold prioritizes identifying more potential churn customers compared with the default 0.5 threshold.

## 8. Model Deployment Using FastAPI

The trained model and selected classification threshold are saved together using Joblib.

FastAPI is used to expose the model through REST API endpoints.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks API status |
| GET | `/model-info` | Returns model information |
| POST | `/predict` | Predicts customer churn |

### Running the API Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the API from the project root:

```bash
python -m uvicorn app.main:app --reload --app-dir backend
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Sample Prediction Request

Send a POST request to `/predict`:

```json
{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}
```

### Sample API Response

```json
{
    "prediction": "Yes",
    "churn_probability": 0.7274
}
```

The API returns the predicted churn class and the estimated probability of churn.

## 9. Docker Deployment

The application is containerized using Docker.

### Build Docker Image

From the project root directory:

```bash
docker build -t customer-churn-api .
```

### Run Docker Container

```bash
docker run -d -p 8000:8000 --name customer-churn-container customer-churn-api
```

### Check Running Containers

```bash
docker ps
```

### Access the API

```text
http://localhost:8000/docs
```

The API can be accessed through the browser while the Docker container is running.

## 10. How to Retrain the Model

After downloading the dataset and placing it at `data/customer_churn.csv`, run:

```bash
python train.py
```

The script performs preprocessing, trains the Logistic Regression model, evaluates different classification thresholds, evaluates the final model, and saves the trained model artifact to the `models/` directory.

## 11. Future Improvements

- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Experiment with other classification algorithms.
- Improve recall and precision through further model evaluation.
- Add model monitoring and performance tracking.
- Explore cloud deployment.
- Implement an automated ML deployment pipeline.

## 12. Author

**Janushree S**

MSc Statistics | Aspiring Machine Learning Engineer

GitHub: [janushreesurendran](https://github.com/janushreesurendran)

---

*This project demonstrates an end-to-end machine learning workflow, from exploratory data analysis and model development to API deployment and Docker containerization.*