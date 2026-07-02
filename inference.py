import joblib

model = joblib.load("best_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

def predict_credit_score(data):

    X = preprocessor.transform(data)

    prediction = model.predict(X)

    return prediction.item()