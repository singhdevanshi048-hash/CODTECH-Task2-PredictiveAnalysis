# CODTECH Task 2 - Predictive Analysis Using Machine Learning

## Objective

The objective of this project is to build a machine learning model capable of predicting student mathematics performance based on demographic and academic factors. The project demonstrates the complete machine learning workflow, including data preprocessing, feature selection, model training, evaluation, visualization, and user-based prediction.

## Dataset

**Students Performance Dataset**

The dataset contains 1000 student records with the following attributes:

* Gender
* Race/Ethnicity
* Parental Level of Education
* Lunch Type
* Test Preparation Course
* Reading Score
* Writing Score
* Math Score (Target Variable)

## Technologies Used

* Python
* Pandas
* Scikit-Learn
* Matplotlib

## Machine Learning Workflow

### 1. Data Loading

The dataset was loaded using Pandas for analysis and preprocessing.

### 2. Feature Selection

Selected features:

* Gender
* Race/Ethnicity
* Parental Level of Education
* Lunch Type
* Test Preparation Course
* Reading Score
* Writing Score

Target Variable:

* Math Score

### 3. Data Preprocessing

Categorical variables were converted into numerical format using One-Hot Encoding.

### 4. Train-Test Split

The dataset was divided into:

* Training Data: 80%
* Testing Data: 20%

### 5. Model Training

A Linear Regression model was trained using the training dataset.

### 6. Prediction

The trained model generated predictions for student mathematics scores.

### 7. Model Evaluation

Performance was evaluated using:

* Mean Absolute Error (MAE)
* R² Score

### Results

* MAE: 4.21
* R² Score: 0.88

The model achieved strong predictive performance with approximately 88% accuracy in explaining score variation.

### 8. Data Visualization

A bar graph was generated to compare Actual Scores and Predicted Scores.

### 9. User-Based Prediction

An interactive prediction system was implemented where users can enter student details and receive a predicted mathematics score.

## Project Files

* StudentsPerformance.csv.csv
* task2_ml.py
* prediction_graph.png
* prediction_results.csv
* README.md

## How to Run

```bash
pip install pandas matplotlib scikit-learn

python task2_ml.py
```

## Output

* Model Performance Metrics
* Prediction Results CSV
* Visualization Graph
* Interactive User Prediction

## Conclusion

This project successfully demonstrates the implementation of a Machine Learning based Predictive Analysis system using Linear Regression. The model effectively predicts student mathematics performance and provides meaningful insights through evaluation metrics and visualization.
