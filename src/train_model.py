import pandas as pd
import joblib
from sklearn.ensemble import AdaBoostRegressor
from sklearn.pipeline import Pipeline
from src.data_preprocessing import preprocess_data

def train_regressor():
    print("Training AdaBoost Regressor...")
    df = pd.read_csv('data/insurance.csv')
    
    X = df.drop(columns=['charges'])
    y = df['charges']
    
    _, _, _, _, preprocessor = preprocess_data(df)
    
    # Define Regressor Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', AdaBoostRegressor(n_estimators=50, learning_rate=1.0, random_state=42))
    ])
    
    pipeline.fit(X, y)
    joblib.dump(pipeline, 'models/model.pkl')
    print("Success: AdaBoost Regressor Pipeline exported to models/model.pkl")

if __name__ == '__main__':
    train_regressor()