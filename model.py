import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import warnings
import os


warnings.filterwarnings('ignore')

print("Script started...")


csv_file = "netflix_customer_churn.csv"


if not os.path.exists(csv_file):
    print(f"Error: File not found.")
    print(f"Please make sure '{csv_file}' is in the same folder as 'model.py'.")
else:
    print(f"Loading data from '{csv_file}'...")
    df = pd.read_csv(csv_file)

    print("Preprocessing data...")
    if 'customer_id' in df.columns:
        df.drop('customer_id', axis=1, inplace=True)
        print("'customer_id' column dropped.")

    numeric_cols = df.select_dtypes(include=np.number).columns
    if df[numeric_cols].isnull().sum().sum() > 0:
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        print("Null values in numeric columns filled with median.")
    else:
        print("No null values found in numeric columns.")



    print("Creating new features...")

    df['watch_hours'] = pd.to_numeric(df['watch_hours'], errors='coerce').fillna(0)
    df['monthly_fee'] = pd.to_numeric(df['monthly_fee'], errors='coerce').fillna(0)
    df['last_login_days'] = pd.to_numeric(df['last_login_days'], errors='coerce').fillna(0)

    df['value_for_money'] = df['watch_hours'] / (df['monthly_fee'] + 1)
    df['engagement_score'] = df['watch_hours'] / (df['last_login_days'] + 1)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    print("Created 'value_for_money' and 'engagement_score'.")
    


    print("Creating and saving visualizations...")

    plt.figure(figsize=(6, 4))
    sns.countplot(x='churned', data=df)
    plt.title('Churn Distribution (0 = No Churn, 1 = Churn)')
    plt.savefig('churn_distribution.png')
    plt.close()

    plt.figure(figsize=(16, 12))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f', annot_kws={"size": 8})
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')
    plt.close()

    print("Saved 'churn_distribution.png' and 'correlation_heatmap.png'")




    print("Preparing data for modeling...")
    X = df.drop('churned', axis=1)
    y = df['churned']

    numeric_features = ['age', 'watch_hours', 'last_login_days', 'monthly_fee', 
                        'number_of_profiles', 'avg_watch_time_per_day',
                        'value_for_money', 'engagement_score']
    
    categorical_features = ['gender', 'subscription_type', 'region', 'device', 
                            'payment_method', 'favorite_genre']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")
    



    print("Building preprocessing and model pipeline...")

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='drop'
    )

    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])



    print("Training model pipeline...")

    model_pipeline.fit(X_train, y_train)
    print("Model training complete.")


    
    print("\n--- Model Evaluation ---")
    y_pred = model_pipeline.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Confusion Matrix (no change)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Saved 'confusion_matrix.png'")

    # --- 7. Save Artifacts (NEW: Save Pipeline Only) ---
    print("\nSaving model pipeline...")
    # We only need to save the single pipeline object.
    # It contains the preprocessor AND the model.
    pickle.dump(model_pipeline, open('model.pkl', 'wb'))
    
    # --- DELETED ---
    # We no longer save scaler.pkl or label_encoders.pkl
    
    print("--- Project Complete! ---")
    print("Saved 'model.pkl' (contains all preprocessing and the model).")