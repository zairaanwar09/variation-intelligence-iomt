import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from lightgbm import LGBMClassifier

def train_model(df):
    print("\n STEP 3: MODEL TRAINING \n")

    # Separate features
    X = df.drop("label", axis=1)
    y = df["label"]

    print(f"\n Feature matrix : {X.shape[0]} samples × {X.shape[1]} features")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n   Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    # Scale
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))

    
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        class_weight=class_weights,
        random_state=42,
        verbose=-1
    )

    print("\n Training model...")
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)

    print(f"   Test Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"   Test F1        : {f1_score(y_test, y_pred, average='weighted'):.4f}")

    return model, X_test, y_test, X_train