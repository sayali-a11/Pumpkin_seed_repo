#  Pumpkin Seed Classification System  
### Machine Learning Pipeline with Flask Deployment

A modular, production-style Machine Learning project that classifies pumpkin seed varieties using morphological features and deploys the best-performing model via a Flask web application.

---

##  Project Overview

This project implements a complete end-to-end Machine Learning workflow:

- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Multiple ML model training
- Model evaluation using ROC curves & metrics
- Best model selection
- Model serialization
- Web deployment using Flask

The project follows a **clean, scalable, and industry-standard folder structure**.

---

##  Models Implemented

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Multinomial Naive Bayes
- Gradient Boosting

 **Best Model Selected:** Random Forest (based on ROC and evaluation metrics)

---

##  Model Evaluation Techniques

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve Analysis
- Feature Importance

---

##  Project Structure

```
Pumpkin_seed_project/
│
├── .venv/                         # Virtual environment
│
├── pumpkin_seed_project/
│   │
│   ├── data/
│   │   ├── raw/
│   │   │   └── pumpkin_seed.csv
│   │   └── processed/
│   │       └── cleaned_data.csv
│   │
│   ├── models/
│   │   ├── best_model.pkl
│   │   ├── trained_model.pkl
│   │   └── scaler.pkl
│   │
│   ├── notebooks/
│   │   └── pumpkin_analysis.ipynb
│   │
│   ├── reports/
│   │   └── figures/
│   │       ├── roc_Decision Tree.png
│   │       ├── roc_Gradient Boosting.png
│   │       ├── roc_KNN.png
│   │       ├── roc_Logistic Regression.png
│   │       ├── roc_Multinomial Naive Bayes.png
│   │       ├── roc_Random Forest.png
│   │       └── roc_Support Vector Machine.png
│   │
│   ├── src/
│   │   ├── __init__.py
│   │   ├── data_preprocessing.py
│   │   ├── eda.py
│   │   ├── evaluation.py
│   │   └── model_training.py
│   │
│   ├── static/
│   │   └── images/
│   │       ├── bg.jpg
│   │       ├── kabak.jpg
│   │       └── urgub.jpg
│   │
│   ├── templates/
│   │   ├── index.html
│   │   ├── predict.html
│   │   └── result.html
│   │
│   ├── app.py
│   ├── main.py
│   ├── prediction_report.pdf
│   ├── requirements.txt
│   └── README.md
│
└── main.py
```

---

##  System Architecture

```
Raw Dataset
     ↓
Data Preprocessing (Cleaning + Scaling)
     ↓
EDA & Feature Analysis
     ↓
Model Training (Multiple Algorithms)
     ↓
Model Evaluation (ROC, Metrics)
     ↓
Best Model Selection
     ↓
Model Serialization (.pkl)
     ↓
Flask Web Application
     ↓
User Prediction Interface
```

---

##  Tech Stack

### Programming
- Python

### Machine Learning
- Scikit-learn
- NumPy
- Pandas

### Visualization
- Matplotlib
- Seaborn

### Deployment
- Flask
- Pickle

### Development Tools
- PyCharm
- Jupyter Notebook
- Git & GitHub

---

##  How to Run the Project

### 1️ Clone the Repository

```bash
git clone https://github.com/your-username/pumpkin-seed-project.git
cd pumpkin-seed-project
```

### 2 Create Virtual Environment

```bash
python -m venv .venv
```

Activate:

Windows:
```bash
.venv\Scripts\activate
```

Mac/Linux:
```bash
source .venv/bin/activate
```

### 3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️  Run Flask Application

```bash
python app.py
```

Open in browser:
```
http://127.0.0.1:5000
```

---

##  Key Highlights (For Recruiters)

✔ Clean modular project structure  
✔ Industry-style ML pipeline  
✔ Multiple model comparison  
✔ ROC curve performance analysis  
✔ Model serialization  
✔ Flask deployment  
✔ Separation of data, models, and source code  
✔ Scalable architecture  

---

## What This Project Demonstrates

- Understanding of supervised learning algorithms
- Model comparison & selection
- Bias-variance tradeoff knowledge
- Real-world ML deployment skills
- Clean code architecture
- Software engineering best practices

---

##  Future Improvements

- REST API version using FastAPI
- Docker containerization
- Cloud deployment (AWS/GCP)
- CI/CD pipeline integration
- Image-based classification using CNN

---

##  Author

**Sayali Balasaheb Sutar**  
Bachelor of Computer Engineering  
Specialization: Artificial Intelligence & Machine Learning  

---

 If you found this project useful, consider giving it a star!