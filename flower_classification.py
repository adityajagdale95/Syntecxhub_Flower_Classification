# from sklearn.datasets import load_iris
# import pandas as pd

# iris = load_iris()

# df = pd.DataFrame(
#     iris.data,
#     columns=iris.feature_names
# )

# df["species"] = iris.target

# print(df.head())

# df["species"] = iris.target

# df.info()

# print(df.isnull().sum())

# print(df.describe())


# import matplotlib.pyplot as plt
# import seaborn as sns

# df["species"] = df["species"].map({
#     0: "setosa",
#     1: "versicolor",
#     2: "virginica"
# })  

# sns.pairplot(df, hue="species")

# plt.show()

# from sklearn.model_selection import train_test_split

# df["species"] = iris.target

# X = df.drop("species", axis=1)
# y = df["species"]

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42
# )

# print("Training Data:", len(X_train))
# print("Testing Data:", len(X_test))

# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score

# lr = LogisticRegression(max_iter=200)

# lr.fit(X_train, y_train)
# lr_pred = lr.predict(X_test)

# lr_accuracy = accuracy_score(y_test, lr_pred)

# print("Logistic Regression Accuracy:", lr_accuracy)

# from sklearn.tree import DecisionTreeClassifier
# dt = DecisionTreeClassifier()

# dt.fit(X_train, y_train)

# dt_pred = dt.predict(X_test)

# dt_accuracy = accuracy_score(y_test, dt_pred)

# print("Decision Tree Accuracy:", dt_accuracy)

# print("\nModel Comparison")

# print("Logistic Regression :", lr_accuracy)

# print("Decision Tree :", dt_accuracy)

# from sklearn.metrics import confusion_matrix

# cm = confusion_matrix(y_test, lr_pred)

# print(cm)

# sns.heatmap(cm, annot=True, fmt='d')

# plt.title("Confusion Matrix")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")

# plt.show()

# print("\n----- Flower Prediction System -----")

# sl = float(input("Enter Sepal Length: "))
# sw = float(input("Enter Sepal Width: "))
# pl = float(input("Enter Petal Length: "))
# pw = float(input("Enter Petal Width: "))

# prediction = lr.predict([[sl, sw, pl, pw]])

# print("\nPredicted Flower Species:")

# if prediction[0] == 0:
#     print("Setosa")
# elif prediction[0] == 1:
#     print("Versicolor")
# else:
#     print("Virginica")

# Flower Classification using Iris Dataset

# ==========================
# Import Libraries
# ==========================


# Flower Classification using Iris Dataset

# ==========================
# Import Libraries
# ==========================

from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

# ==========================
# Load Dataset
# ==========================

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

# ==========================
# EDA (Exploratory Data Analysis)
# ==========================

print("\n===== First 5 Rows =====")
print(df.head())

print("\n===== Dataset Information =====")
df.info()

print("\n===== Missing Values =====")
print(df.isnull().sum())

print("\n===== Statistical Summary =====")
print(df.describe())

# ==========================
# Data Visualization
# ==========================

plot_df = df.copy()

plot_df["species"] = plot_df["species"].map({
    0: "setosa",
    1: "versicolor",
    2: "virginica"
})

sns.pairplot(plot_df, hue="species")

plt.show()

# ==========================
# Train Test Split
# ==========================

X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n===== Train Test Split =====")
print("Training Data:", len(X_train))
print("Testing Data :", len(X_test))

# ==========================
# Logistic Regression
# ==========================

lr = LogisticRegression(max_iter=200)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)

print("\n===== Logistic Regression =====")
print("Accuracy:", lr_accuracy)

# ==========================
# Decision Tree
# ==========================

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("\n===== Decision Tree =====")
print("Accuracy:", dt_accuracy)

# ==========================
# Model Comparison
# ==========================

print("\n===== Model Comparison =====")

print("Logistic Regression :", lr_accuracy)

print("Decision Tree       :", dt_accuracy)

# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(y_test, lr_pred)

print("\n===== Confusion Matrix =====")
print(cm)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================
# Flower Prediction System
# ==========================

print("\n===== Flower Prediction System =====")

sl = float(input("Enter Sepal Length (cm): "))
sw = float(input("Enter Sepal Width (cm): "))
pl = float(input("Enter Petal Length (cm): "))
pw = float(input("Enter Petal Width (cm): "))

new_flower = pd.DataFrame(
    [[sl, sw, pl, pw]],
    columns=iris.feature_names
)

prediction = lr.predict(new_flower)

print("\nPredicted Flower Species:")
print(iris.target_names[prediction[0]])