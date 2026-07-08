"""
MLRIT.ipynb — full notebook run as a script to verify correctness.
"""
import os, warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (no window needed)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix, roc_curve
)
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import label_binarize

print("=" * 60)
print("CELL 1 — Packages imported OK")
print("=" * 60)

# ── CELL 2 — Skip (traffic_data.csv already exists) ──────────────
print("\nCELL 2 — Dataset already exists, skipping generation.")

# ── CELL 3 — Load dataset ─────────────────────────────────────────
print("\nCELL 3 — Loading dataset...")
TRAFFIC_DATA_PATH = "Dataset/traffic_data.csv"
dataset = pd.read_csv(TRAFFIC_DATA_PATH)
print(f"  Shape  : {dataset.shape}")
print(f"  Columns: {list(dataset.columns)}")

# ── CELL 4 — EDA: Traffic Congestion Over Time ────────────────────
print("\nCELL 4 — Plotting traffic congestion over time...")
plt.figure(figsize=(10, 4), dpi=100)
plt.plot(dataset['date_time'].iloc[:30], dataset['congestion'].iloc[:30], color='tab:red')
plt.gca().set(title="Datewise Traffic Congestion", xlabel='date_time', ylabel="Traffic Congestion")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("out_cell4_congestion_time.png")
plt.close()
print("  Saved: out_cell4_congestion_time.png")

# ── CELL 5 — Direction Distribution ──────────────────────────────
print("\nCELL 5 — Direction distribution plots...")
direction_data = dataset['direction'].ravel()
labels_dir, count = np.unique(direction_data, return_counts=True)

plt.figure(figsize=(6, 6))
plt.pie(count, labels=labels_dir, autopct='%.0f%%')
plt.title("Distribution of Directions")
plt.tight_layout()
plt.savefig("out_cell5_pie.png")
plt.close()

dataset.groupby('direction')['congestion'].sum().plot.barh(figsize=(6, 3))
plt.xlabel('Traffic Congestion')
plt.ylabel('Direction')
plt.title("Congestion by Direction")
plt.tight_layout()
plt.savefig("out_cell5_barh.png")
plt.close()
print("  Saved: out_cell5_pie.png, out_cell5_barh.png")

# ── CELL 6 — Missing Values ────────────────────────────────────────
print("\nCELL 6 — Missing values:")
print(dataset.isnull().sum().to_string())

# ── CELL 7 — Feature Engineering ──────────────────────────────────
print("\nCELL 7 — Expanding date_time features...")
dataset['date_time'] = pd.to_datetime(dataset['date_time'])
dataset['year']   = dataset['date_time'].dt.year
dataset['month']  = dataset['date_time'].dt.month
dataset['day']    = dataset['date_time'].dt.day
dataset['hour']   = dataset['date_time'].dt.hour
dataset['minute'] = dataset['date_time'].dt.minute
dataset['second'] = dataset['date_time'].dt.second
print(f"  Columns now: {list(dataset.columns)}")

# ── CELL 8 — Day/Month-wise EDA ────────────────────────────────────
print("\nCELL 8 — Day/Month wise plots...")
data_day = (dataset.groupby(['direction', 'day'])['congestion']
            .sum().sort_values(ascending=False).reset_index())
g = sns.catplot(x="direction", y="congestion", hue='day', data=data_day, kind='point')
g.figure.suptitle("Day-wise Traffic Congestion")
plt.tight_layout()
plt.savefig("out_cell8_daywise.png")
plt.close()

data_mon = (dataset.groupby(['direction', 'month'])['congestion']
            .sum().sort_values(ascending=False).reset_index())
g = sns.catplot(x="direction", y="congestion", hue='month', data=data_mon)
g.figure.suptitle("Month-wise Traffic Congestion")
plt.tight_layout()
plt.savefig("out_cell8_monthwise.png")
plt.close()
print("  Saved: out_cell8_daywise.png, out_cell8_monthwise.png")

# ── CELL 9 — Label Encoding & Split ───────────────────────────────
print("\nCELL 9 — Encoding labels...")
encoder1 = LabelEncoder()   # weather_main
encoder2 = LabelEncoder()   # weather_description
encoder3 = LabelEncoder()   # direction (target)

dataset['weather_main']        = encoder1.fit_transform(dataset['weather_main'].astype(str))
dataset['weather_description'] = encoder2.fit_transform(dataset['weather_description'].astype(str))
dataset['direction']           = encoder3.fit_transform(dataset['direction'].astype(str))

dataset.drop('date_time', axis=1, inplace=True)
labels = encoder3.classes_          # direction class names

Y = dataset['direction'].ravel()
dataset.drop('direction', axis=1, inplace=True)
X = dataset.values

sc1 = MinMaxScaler(feature_range=(0, 1))
X = sc1.fit_transform(X)
print(f"  X shape : {X.shape}")
print(f"  Classes : {labels}")

# ── CELL 10 — Train/Test Split ─────────────────────────────────────
print("\nCELL 10 — Train/test split...")
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"  Total    : {X.shape[0]}")
print(f"  Features : {X.shape[1]}")
print(f"  Train    : {X_train.shape[0]}")
print(f"  Test     : {X_test.shape[0]}")

accuracy  = []
precision = []
recall    = []
fscore    = []

# ── CELL 11 — calculateMetrics ─────────────────────────────────────
def calculateMetrics(algorithm, testY, predict):
    p = precision_score(testY, predict, average='macro') * 100
    r = recall_score(testY, predict, average='macro') * 100
    f = f1_score(testY, predict, average='macro') * 100
    a = accuracy_score(testY, predict) * 100

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    print(f"  {algorithm} Accuracy  : {a:.2f}%")
    print(f"  {algorithm} Precision : {p:.2f}%")
    print(f"  {algorithm} Recall    : {r:.2f}%")
    print(f"  {algorithm} F-Score   : {f:.2f}%")

    conf_matrix = confusion_matrix(testY, predict)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))

    ax = sns.heatmap(conf_matrix, xticklabels=labels, yticklabels=labels,
                     annot=True, cmap="viridis", fmt="g", ax=axs[0])
    ax.set_ylim([0, len(labels)])
    axs[0].set_title(f"{algorithm} — Confusion Matrix")
    axs[0].set_xlabel("Predicted")
    axs[0].set_ylabel("Actual")

    try:
        classes     = np.unique(testY)
        testY_bin   = label_binarize(testY,   classes=classes)
        pred_bin    = label_binarize(predict,  classes=classes)

        if testY_bin.shape[1] == 1:
            fpr, tpr, _ = roc_curve(testY, predict, pos_label=classes[1])
            axs[1].plot(fpr, tpr, label='ROC')
        else:
            for i in range(testY_bin.shape[1]):
                fpr, tpr, _ = roc_curve(testY_bin[:, i], pred_bin[:, i])
                axs[1].plot(fpr, tpr, label=f'Class {classes[i]}')

        axs[1].plot([0, 1], [0, 1], 'k--', label='Random')
        axs[1].set_title(f"{algorithm} — ROC AUC Curve")
        axs[1].set_xlabel('False Positive Rate')
        axs[1].set_ylabel('True Positive Rate')
        axs[1].legend(loc='lower right', fontsize=7)
    except Exception as e:
        axs[1].text(0.5, 0.5, f'ROC not available:\n{e}', ha='center', va='center')

    plt.tight_layout()
    safe_name = algorithm.replace(' ', '_')
    plt.savefig(f"out_{safe_name}_metrics.png")
    plt.close()
    print(f"  Saved: out_{safe_name}_metrics.png")

print("\nCELL 11 — calculateMetrics() defined.")

# ── CELL 12 — SVM ──────────────────────────────────────────────────
print("\nCELL 12 — Training SVM...")
svm_cls = svm.SVC()
svm_cls.fit(X_train, y_train)
predict = svm_cls.predict(X_test)
calculateMetrics("SVM", y_test, predict)

# ── CELL 13 — Decision Tree ────────────────────────────────────────
print("\nCELL 13 — Training Decision Tree...")
dt_cls = DecisionTreeClassifier(random_state=42)
dt_cls.fit(X_train, y_train)
predict = dt_cls.predict(X_test)
calculateMetrics("Decision Tree", y_test, predict)

# ── CELL 14 — Random Forest ────────────────────────────────────────
print("\nCELL 14 — Training Random Forest...")
rf_cls = RandomForestClassifier(random_state=42)
rf_cls.fit(X_train, y_train)
predict = rf_cls.predict(X_test)
calculateMetrics("Random Forest", y_test, predict)

# ── CELL 15 — Performance Comparison ─────────────────────────────
print("\nCELL 15 — Performance comparison graph...")
algorithm_names = ['SVM', 'Decision Tree', 'Random Forest']
metrics_names   = ['Accuracy', 'Precision', 'Recall', 'FSCORE']
metrics_values  = [accuracy, precision, recall, fscore]

rows = []
for alg_i, alg in enumerate(algorithm_names):
    for met_i, met in enumerate(metrics_names):
        rows.append([alg, met, metrics_values[met_i][alg_i]])

df = pd.DataFrame(rows, columns=['Algorithm', 'Metric', 'Value'])
df.pivot(index='Algorithm', columns='Metric', values='Value').plot(
    kind='bar', figsize=(8, 4), rot=0
)
plt.title("All Algorithms — Performance Comparison")
plt.ylabel("Score (%)")
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig("out_cell15_comparison.png")
plt.close()
print("  Saved: out_cell15_comparison.png")

# ── CELL 16 — Summary Table ────────────────────────────────────────
print("\nCELL 16 — Performance summary:")
summary = pd.DataFrame({
    'Algorithm':    algorithm_names,
    'Accuracy (%)': [round(v, 2) for v in accuracy],
    'Precision (%)':[round(v, 2) for v in precision],
    'Recall (%)':   [round(v, 2) for v in recall],
    'F-Score (%)':  [round(v, 2) for v in fscore],
})
print(summary.to_string(index=False))

# ── CELL 17 — Route Prediction ────────────────────────────────────
print("\nCELL 17 — Route prediction on test data...")
TEST_DATA_PATH = "Dataset/testData.csv"
test_raw = pd.read_csv(TEST_DATA_PATH)
temp = test_raw.values.copy()
test_raw.fillna(0, inplace=True)
test_raw['date_time'] = pd.to_datetime(test_raw['date_time'])
test_raw['year']   = test_raw['date_time'].dt.year
test_raw['month']  = test_raw['date_time'].dt.month
test_raw['day']    = test_raw['date_time'].dt.day
test_raw['hour']   = test_raw['date_time'].dt.hour
test_raw['minute'] = test_raw['date_time'].dt.minute
test_raw['second'] = test_raw['date_time'].dt.second
test_raw.drop('date_time', axis=1, inplace=True)

test_raw['weather_main']        = encoder1.transform(test_raw['weather_main'].astype(str))
test_raw['weather_description'] = encoder2.transform(test_raw['weather_description'].astype(str))

# Drop 'direction' column if present in test data (not a feature here)
if 'direction' in test_raw.columns:
    test_raw.drop('direction', axis=1, inplace=True)

testData = sc1.transform(test_raw.values)
predict_routes = dt_cls.predict(testData)

for i in range(len(predict_routes)):
    print(f"  Record {i+1}: {temp[i]} -> Suggested Route: {labels[predict_routes[i]]}")

# ── CELL 18 — Accident Severity ───────────────────────────────────
print("\nCELL 18 — Accident Severity Prediction...")
ACCIDENT_TRAIN_PATH = "Dataset/US_Accidents_Dec21_updated.csv"
ACCIDENT_TEST_PATH  = "Dataset/accident_testData.csv"

acc_dataset = pd.read_csv(ACCIDENT_TRAIN_PATH)
columns = acc_dataset.columns.tolist()
acc_label_encoders = []

for col in columns:
    if acc_dataset[col].dtype == object:
        le = LabelEncoder()
        acc_dataset[col] = le.fit_transform(acc_dataset[col].astype(str))
        acc_label_encoders.append(le)
    elif acc_dataset[col].dtype == bool:
        acc_dataset[col] = acc_dataset[col].astype(int)

Y_acc = acc_dataset['Severity'].ravel()
acc_dataset.drop('Severity', axis=1, inplace=True)
acc_dataset = acc_dataset.apply(lambda x: x.fillna(x.mean()))

scaler_acc = MinMaxScaler()
X_acc = scaler_acc.fit_transform(acc_dataset.values)

X_acc_train, X_acc_test, y_acc_train, y_acc_test = train_test_split(
    X_acc, Y_acc, test_size=0.2, random_state=42)

rf_acc = RandomForestClassifier(random_state=42)
rf_acc.fit(X_acc_train, y_acc_train)
acc_pred_test = rf_acc.predict(X_acc_test)
print(f"  Accident model trained. Test Accuracy: {accuracy_score(y_acc_test, acc_pred_test)*100:.2f}%")

acc_test_df = pd.read_csv(ACCIDENT_TEST_PATH)
# Encode object and bool columns using the same encoders
enc_idx = 0
for col in acc_test_df.columns:
    if acc_test_df[col].dtype == object:
        if enc_idx < len(acc_label_encoders):
            acc_test_df[col] = acc_label_encoders[enc_idx].transform(
                acc_test_df[col].astype(str))
            enc_idx += 1
    elif acc_test_df[col].dtype == bool:
        acc_test_df[col] = acc_test_df[col].astype(int)

acc_test_df.fillna(0, inplace=True)
acc_test_df = acc_test_df.apply(lambda x: x.fillna(x.mean()))
test_scaled = scaler_acc.transform(acc_test_df.values)
test_predictions = rf_acc.predict(test_scaled)

for i, pred in enumerate(test_predictions):
    print(f"  Test Record {i+1} -> Predicted Severity Level: {pred}")

print("\n" + "=" * 60)
print("ALL CELLS COMPLETED SUCCESSFULLY")
print("=" * 60)
