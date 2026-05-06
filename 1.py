
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score
from sklearn.metrics import classification_report, roc_curve

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("C:\\Users\\KIIT\\Downloads\\archive (11)\\Epileptic Seizure Recognition.csv")
print(df.head())



df = df.select_dtypes(include=[np.number])


X = df.iloc[:, :-1]
y = df.iloc[:, -1]


y = y.apply(lambda x: 1 if x == 1 else 0)


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

svc_model = SVC(kernel='rbf', probability=True)

rf_model = RandomForestClassifier(n_estimators=200, random_state=42)

gb_model = GradientBoostingClassifier(n_estimators=150)

knn_model = KNeighborsClassifier(n_neighbors=5)

log_model = LogisticRegression(max_iter=1000)

voting_model = VotingClassifier(
    estimators=[
        ('svc', svc_model),
        ('rf', rf_model),
        ('gb', gb_model)
    ],
    voting='soft'
)

stack_model = StackingClassifier(
    estimators=[
        ('svc', svc_model),
        ('rf', rf_model),
        ('gb', gb_model)
    ],
    final_estimator=LogisticRegression()
)

models = {
    "Stacking": stack_model,
    "SVC": svc_model,
    "Voting": voting_model,
    "RandomForest": rf_model,
    "KNN": knn_model,
    "Logistic Regression": log_model,
    "GradientBoosting": gb_model
}



results = []

plt.figure(figsize=(10,6))

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append([name, acc, rec, auc, prec, f1])

    print("\nClassification Report:", name)
    print(classification_report(y_test, y_pred))

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.2f}")


# 6. RESULT TABLE


results_df = pd.DataFrame(results, columns=[
    "model","accuracy","recall","auc","precision","fscore"
])

print("\nFinal Comparison Table")
print(results_df)


# 7. ROC CURVE


plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()


# 8. ACCURACY GRAPH


plt.figure(figsize=(10,5))
sns.barplot(x="model", y="accuracy", data=results_df)
plt.title("Accuracy Comparison")
plt.xticks(rotation=45)
plt.show()


# 9. MULTI-METRIC GRAPH


metrics = ["accuracy","recall","auc","precision","fscore"]

results_df.set_index("model")[metrics].plot(kind="bar", figsize=(12,6))

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=45)
plt.legend(loc="upper right")
plt.show()
