#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 30 01:16:38 2025

@author: winsicheng
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

df = pd.read_csv("/Users/winsicheng/Downloads/earthquake_data_tsunami 2.csv")

X = df.drop(columns=['tsunami'])
y = df['tsunami']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

log_reg = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)

log_reg.fit(X_train, y_train)
y_pred = log_reg.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

precision = report['1']['precision']
recall = report['1']['recall']
f1 = report['1']['f1-score']

print("Accuracy:", accuracy)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']
values = [accuracy, precision, recall, f1]

plt.figure(figsize=(7, 5))
bars = plt.bar(metrics, values)

# Guided By AI to show a graph of Metric Scores
for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.01,
        f"{bar.get_height():.2f}",
        ha='center',
        fontsize=10,
        fontweight='bold'
    )

plt.ylim(0, 1)
plt.title("Model Evaluation Metrics", fontsize=14, fontweight='bold')
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.show()
