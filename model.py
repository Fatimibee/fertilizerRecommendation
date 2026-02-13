import pandas as pd
import numpy as np
import joblib
from sklearn.utils import shuffle
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

def train_and_save_model(csv_path):
    print("--- Starting Model Training Pipeline ---")
    
    # 1. Load Data
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: {csv_path} not found. Ensure the CSV is in the same folder.")
        return

    # 2. Preprocessing & Shuffling
    df = shuffle(df, random_state=42)
    
    # 3. Feature & Target Selection
    features = ['Soilcolor_enc', 'label_enc', 'Ph', 'Rain_Category', 'Soil_Health_Index']
    targets = ['Urea_kg_ha', 'DAP_kg_ha', 'MOP_kg_ha']
    
    X = df[features]
    y = df[targets]
    
    # 4. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Model Definition
    model = MultiOutputRegressor(RandomForestRegressor(
        n_estimators=100, 
        max_depth=5, 
        random_state=42
    ))
    
    # 6. Fitting
    print("Training model...")
    model.fit(X_train, y_train)
    
    # 7. Evaluation
    y_pred = model.predict(X_test)
    print("\n--- Model Performance Results ---")
    for i, col in enumerate(targets):
        r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
        mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
        print(f"{col}: R² Score = {r2:.4f}, Mean Error = {mae:.2f} kg/ha")
    
    # 8. Export for Streamlit
    # Saving as a dictionary is best practice for app compatibility
    model_data = {
        'model': model,
        'features': features,
        'targets': targets
    }
    
    joblib.dump(model_data, 'fertilizer_model_v1.pkl')
    print("\nSuccess! 'fertilizer_model_v1.pkl' has been updated.")

if __name__ == "__main__":
    # Change 'final_app_ready_data.csv' to your actual CSV filename
    train_and_save_model('final_app_ready_data.csv')