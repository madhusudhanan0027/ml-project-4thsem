import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

# -----------------------------
# CREATE DATASET (no CSV needed)
# -----------------------------
data = pd.DataFrame({
    'quantity': [2,1,1.5,10,1,3,2,0.5,4,2.5,3,1.2,2.2,3.5,1.8],
    'storage_time': [2,5,3,1,4,1,3,7,2,5,6,2,4,3,5],
    'waste_status': ['No','Yes','Yes','No','Yes','No','Yes','No','No','Yes','Yes','No','Yes','No','Yes']
})

# Features & Target
X = data[['quantity', 'storage_time']]
y = data['waste_status']

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Models
models = {
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "SVM": SVC(kernel='linear'),
    "Logistic Regression": LogisticRegression()
}

# -----------------------------
# SCATTER PLOT
# -----------------------------
plt.figure()
for i, label in enumerate(le.classes_):
    plt.scatter(X[y == i]['quantity'], X[y == i]['storage_time'], label=label)

plt.xlabel("Quantity")
plt.ylabel("Storage Time")
plt.title("Food Waste Data Scatter Plot")
plt.legend()
plt.savefig("scatter_plot.png")
plt.close()

# -----------------------------
# MODEL TRAINING + GRAPHS
# -----------------------------
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"{name} Accuracy: {accuracy_score(y_test, y_pred):.2f}")

    x_min, x_max = X['quantity'].min() - 1, X['quantity'].max() + 1
    y_min, y_max = X['storage_time'].min() - 1, X['storage_time'].max() + 1

    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Decision Boundary
    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3)

    for i, label in enumerate(le.classes_):
        plt.scatter(X[y == i]['quantity'], X[y == i]['storage_time'], label=label)

    plt.xlabel("Quantity")
    plt.ylabel("Storage Time")
    plt.title(f"{name} Decision Boundary")
    plt.legend()
    safe_name = name.replace(" ", "_")
    plt.savefig(f"{safe_name}_decision_boundary.png")
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)

    disp.plot()
    plt.title(f"{name} Confusion Matrix")
    plt.savefig(f"{safe_name}_confusion_matrix.png")
    plt.close()
