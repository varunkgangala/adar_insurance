import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.data_preprocessing import preprocess_data

def evaluate_regressor():
    print("--- Starting AdaBoost Regressor Evaluation ---")
    
    df = pd.read_csv('data/insurance.csv')
    model = joblib.load('models/model.pkl')
    
    _, X_test, _, y_test, _ = preprocess_data(df)
    y_pred = model.predict(X_test)
    
    # Calculate continuous performance metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print("\n================== REGRESSION METRICS ==================")
    print(f"R² Score (Explanation Variance): {r2 * 100:.2f}%")
    print(f"Mean Absolute Error (MAE):       ${mae:.2f}")
    print(f"Root Mean Squared Error (RMSE):  ${rmse:.2f}")
    print("========================================================")

if __name__ == '__main__':
    evaluate_regressor()