import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

def preprocess_data(df):
    """
    Preprocesses the insurance dataframe for an AdaBoost Regressor.
    Target variable is now 'charges'.
    """
    # Target is now numeric charges
    X = df.drop(columns=['charges'])
    y = df['charges']
    
    # Smoker is now an input feature alongside sex and region
    categorical_cols = ['sex', 'region', 'smoker']
    numerical_cols = ['age', 'bmi', 'children']
    
    # Construct preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
        ]
    )
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    preprocessor.fit(X_train)
    
    return X_train, X_test, y_train, y_test, preprocessor