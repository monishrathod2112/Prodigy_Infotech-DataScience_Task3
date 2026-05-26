"""
Bank Marketing Prediction System
Professional Machine Learning Project
"""

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder
)

from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# LOAD DATASET
# =========================

print("\nLoading dataset...\n")

try:

    df = pd.read_csv(
        "bank-full.csv",
        sep=';'
    )

    print("Dataset loaded successfully.\n")

except FileNotFoundError:

    print("ERROR: bank-full.csv not found.")
    exit()

# =========================
# DISPLAY DATASET INFO
# =========================

print("===================================")
print(" BANK MARKETING DATASET ")
print("===================================\n")

print(f"Total Rows    : {df.shape[0]}")
print(f"Total Columns : {df.shape[1]}\n")

# =========================
# FEATURES AND TARGET
# =========================

X = df.drop(columns=["y"])

y = df["y"]

# =========================
# LABEL ENCODING
# =========================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

# =========================
# NUMERICAL & CATEGORICAL
# =========================

num_cols = X.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

cat_cols = X.select_dtypes(
    include=['object']
).columns.tolist()

# =========================
# PREPROCESSING
# =========================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            StandardScaler(),
            num_cols
        ),

        (
            "cat",
            OneHotEncoder(
                handle_unknown='ignore'
            ),
            cat_cols
        )

    ]

)

# =========================
# MACHINE LEARNING PIPELINE
# =========================

model_pipeline = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",

            RandomForestClassifier(

                n_estimators=200,
                max_depth=15,
                random_state=42,
                n_jobs=-1

            )

        )

    ]

)

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_encoded,

    test_size=0.2,

    random_state=42,

    stratify=y_encoded

)

# =========================
# TRAIN MODEL
# =========================

print("Training model...\n")

model_pipeline.fit(X_train, y_train)

print("Model training completed successfully.\n")

# =========================
# PREDICTIONS
# =========================

y_pred = model_pipeline.predict(X_test)

# =========================
# MODEL ACCURACY
# =========================

accuracy = accuracy_score(
    y_test,
    y_pred
)

# =========================
# RESULTS
# =========================

print("===================================")
print(" BANK MARKETING PREDICTION ")
print("===================================\n")

print(f"Model Accuracy : {accuracy * 100:.2f}%\n")

print("Classification Report:\n")

print(

    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    )

)

# =========================
# CONFUSION MATRIX
# =========================

print("Confusion Matrix:\n")

print(

    confusion_matrix(
        y_test,
        y_pred
    )

)

# =========================
# LIVE PREDICTION TEST
# =========================

print("\n===================================")
print(" LIVE PREDICTION TEST ")
print("===================================\n")

sample_data = X.iloc[:5]

sample_predictions = model_pipeline.predict(sample_data)

for i, pred in enumerate(sample_predictions):

    result = encoder.inverse_transform([pred])[0]

    print(f"Customer {i+1} Prediction : {result}")

print("\nProject execution completed successfully.\n")