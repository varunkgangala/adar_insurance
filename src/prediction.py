import pandas as pd

def make_prediction(model, age, sex, bmi, children, smoker, region):
    # Construct a DataFrame with structural consistency matching the training inputs
    input_data = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region
    }])
    
    # Return continuous value prediction directly
    prediction = model.predict(input_data)[0]
    return prediction