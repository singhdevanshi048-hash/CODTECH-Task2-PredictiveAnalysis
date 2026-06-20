import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

print("=" * 60)
print("STUDENT PERFORMANCE PREDICTION USING MACHINE LEARNING")
print("=" * 60)

df = pd.read_csv("StudentsPerformance.csv.csv")

print("\nDataset Loaded Successfully")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

X = df.drop("math score", axis=1)
y = df["math score"]

print("\nSelected Features:")
print(X.columns.tolist())

print("\nTarget Variable:")
print("math score")

X = pd.get_dummies(X, drop_first=True)

print("\nEncoded Dataset Shape:")
print(X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully")


predictions = model.predict(X_test)

print("\nPredictions Generated Successfully")

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMODEL EVALUATION")
print("-" * 30)
print("Mean Absolute Error (MAE):", round(mae, 2))
print("R² Score:", round(r2, 2))

results = pd.DataFrame({
    "Actual Score": y_test.values,
    "Predicted Score": predictions
})

print("\nTop 10 Prediction Results:")
print(results.head(10))

results.to_csv("prediction_results.csv", index=False)

print("\nPrediction Results Saved Successfully")


top10 = results.head(10)

plt.figure(figsize=(10, 5))

x = range(len(top10))

plt.bar(x, top10["Actual Score"], label="Actual Score")
plt.bar(x, top10["Predicted Score"], label="Predicted Score")

plt.xlabel("Students")
plt.ylabel("Math Score")
plt.title("Actual vs Predicted Math Scores")

plt.xticks(x)

plt.legend()

plt.tight_layout()

plt.savefig("prediction_graph.png")

print("\nBar Graph Saved Successfully")


print("\n" + "=" * 60)
print("PREDICT STUDENT MATH SCORE")
print("=" * 60)

gender = input("Enter Gender (male/female): ").strip()

race = input(
    "Enter Race Group (group A/group B/group C/group D/group E): "
).strip()

education = input(
    "Enter Parental Education (bachelor's degree/master's degree/high school/some college/etc): "
).strip()

lunch = input(
    "Enter Lunch Type (standard/free/reduced): "
).strip()

prep = input(
    "Enter Test Preparation Course (none/completed): "
).strip()

reading = float(input("Enter Reading Score: "))
writing = float(input("Enter Writing Score: "))


user_data = pd.DataFrame({
    "gender": [gender],
    "race/ethnicity": [race],
    "parental level of education": [education],
    "lunch": [lunch],
    "test preparation course": [prep],
    "reading score": [reading],
    "writing score": [writing]
})


user_data = pd.get_dummies(user_data)


user_data = user_data.reindex(columns=X.columns, fill_value=0)


predicted_math_score = model.predict(user_data)

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(f"Predicted Math Score: {predicted_math_score[0]:.2f}")

print("\nProject Completed Successfully!")