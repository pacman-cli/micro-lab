import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
import joblib
import os

# --- Configuration ---
DATA_PATH = "/Users/puspo/Downloads/archive"
TRAIN_FILE = os.path.join(DATA_PATH, "unimib_train.csv")
TEST_FILE = os.path.join(DATA_PATH, "unimib_test.csv")
VAL_FILE = os.path.join(DATA_PATH, "unimib_val.csv")

# UniMiB-SHAR Activity Labels (based on dataset documentation/EDA)
# 1-8: Falls, 9-17: ADLs
FALL_LABELS = [1, 2, 3, 4, 5, 6, 7, 8]  # FallingForward, FallingBackward, etc.
ADL_LABELS = [9, 10, 11, 12, 13, 14, 15, 16, 17] # Walking, Standing, etc.

def load_and_preprocess(filepath, sample_size=151):
    """
    Loads UniMiB dataset, maps labels to binary (Fall=1, Non-Fall=0),
    and reshapes into (N_samples, 3, Window_Size).

    The CSV format implies:
    ID, t, ax, ay, az, label, mag
    However, standard UniMiB CSVs often have flattened windows or row-wise samples.
    Let's inspect the `head` output from the notebook analysis:
    ID,t,ax,ay,az,label,mag
    0,0,1.4..., ...
    0,1,1.4..., ...
    ...
    This means it's a long-format CSV where each 'ID' represents a window.
    We need to group by ID.
    """
    print(f"Loading {filepath}...")
    df = pd.read_csv(filepath)

    # Map Labels: 1 represents Fall, 0 represents Non-Fall
    # First, let's look at what the raw labels are in 'label' column.
    # We will assume the Mapping is done AFTER grouping or based on the first label of the group.

    # Optimization: processing row-wise is slow.
    # Let's assume ID uniquely identifies a window.

    ids = df['ID'].unique()
    X_list = []
    y_list = []

    # Group by ID to extract windows
    # Since the file might be large, we can pivot or use groupby
    # But for UniMiB, the 'label' should be consistent within an ID.

    # Efficient extraction:
    # 1. Drop irrelevat columns (t, mag - we will verify mag later)
    # 2. Pivot?
    # Actually, let's just use groupby. It's safe.

    grouped = df.groupby('ID')

    for _, group in grouped:
        # Check label
        raw_label = group['label'].iloc[0]

        # Binary Labeling
        if raw_label in FALL_LABELS:
            y = 1
        else:
            y = 0 # Non-Fall

        # Features
        # x, y, z signals
        # Ensure fixed length of 151
        if len(group) != sample_size:
            # Skip if inconsistent (or pad/truncate)
            continue

        ax = group['ax'].values
        ay = group['ay'].values
        az = group['az'].values

        # Stack: (3, 151) or (151, 3)
        # We will extract statistical features, so (151, 3) is fine
        window_data = np.stack([ax, ay, az], axis=1) # Shape (151, 3)

        X_list.append(window_data)
        y_list.append(y)

    return np.array(X_list), np.array(y_list)

def extract_features(X_raw):
    """
    Extracts lightweight features for ESP32.
    X_raw: (N_samples, 151, 3) -> [ax, ay, az]

    Features per axis (x, y, z) + Magnitude:
    - Mean
    - Std Dev
    - Min
    - Max
    - Energy (Sum of squares / N)
    - SMV (Signal Magnitude Vector) Mean
    """
    print("Extracting features...")
    features = []

    for i in range(len(X_raw)):
        window = X_raw[i] # (151, 3)
        ax, ay, az = window[:, 0], window[:, 1], window[:, 2]

        # 1. Signal Magnitude Vector (SMV)
        # SMV = sqrt(ax^2 + ay^2 + az^2)
        smv = np.sqrt(ax**2 + ay**2 + az**2)

        # Compile signals to iterate
        signals = [ax, ay, az, smv]
        window_feats = []

        for sig in signals:
            # Mean
            mu = np.mean(sig)
            # Std Dev
            sigma = np.std(sig)
            # Max
            mx = np.max(sig)
            # Min
            mn = np.min(sig)
            # Energy
            energy = np.sum(sig**2) / len(sig)
            # Zero Crossing Rate (approximate, centered)
            # Remove DC component (mean) first
            sig_centered = sig - mu
            zcr = ((sig_centered[:-1] * sig_centered[1:]) < 0).sum()

            window_feats.extend([mu, sigma, mx, mn, energy, zcr])

        features.append(window_feats)

    return np.array(features)

def train_and_evaluate(X_train, y_train, X_test, y_test):
    # Scale features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1),
        "SVM": SVC(kernel='rbf', probability=True),
        "MLP (Small)": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500) # Small for embedded
    }

    best_model = None
    best_f1 = 0
    best_name = ""

    results = {}

    print("\n--- Model Evaluation ---")
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"\n{name}:")
        print(f"Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")
        print(classification_report(y_test, y_pred))

        results[name] = {"model": model, "f1": f1, "accuracy": acc}

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    print(f"\nBest Model: {best_name} with F1: {best_f1:.4f}")

    return best_model, scaler, best_name

def main():
    # 1. Load Data
    # For speed of initial implementation, let's load a subset or full?
    # The files are largeish but manageable.
    X_train_raw, y_train = load_and_preprocess(TRAIN_FILE)
    X_test_raw, y_test = load_and_preprocess(TEST_FILE)

    print(f"Training Data Shape: {X_train_raw.shape}")
    print(f"Test Data Shape: {X_test_raw.shape}")

    # 2. Extract Features
    X_train_feats = extract_features(X_train_raw)
    X_test_feats = extract_features(X_test_raw)

    print(f"Feature Vector Shape: {X_train_feats.shape}")

    # 3. Train & Evaluate
    best_model, scaler, best_name = train_and_evaluate(X_train_feats, y_train, X_test_feats, y_test)

    # 4. Save Artifacts for Deployment
    print(f"\nSaving {best_name} artifacts...")
    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")

    # 5. Generate C-Code / TFLite (Optional - Next Step)
    # We will do this in a separate script or function after verification.

if __name__ == "__main__":
    main()
