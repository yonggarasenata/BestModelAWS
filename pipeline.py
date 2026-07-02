import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import DataPreprocessor
from trainer import ModelTrainer
from evaluation import ModelEvaluator
import mlflow
import pickle


def run_pipeline(data_path):

    # Load Dataset
    df = pd.read_csv(data_path)

    # Preprocessing 
    preprocessor = DataPreprocessor()
    df = preprocessor.fit_transform(df)

    # Feature & Target
    X = df.drop(columns=['Credit_Score'])
    y = df['Credit_Score']

    # Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Training Model
    trainer = ModelTrainer()
    models = trainer.train(X_train, y_train)

    # Evaluate Model
    evaluator = ModelEvaluator()

    best_model = None
    best_f1 = 0

    for name, model in trainer.models.items():

        with mlflow.start_run(run_name=name):

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            metrics = evaluator.evaluate(
                y_test,
                y_pred
            )

            mlflow.log_param("model", name)

            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)

            if metrics["f1_macro"] > best_f1:
                best_f1 = metrics["f1_macro"]
                best_model = model

    return best_model, preprocessor


if __name__ == "__main__":

    mlflow.set_experiment("credit_score_pipeline")

    best_model, preprocessor = run_pipeline('data_C.csv')

    with open("best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    with open("preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)

    print("Successfully Saved!")