from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

class ModelTrainer:

    def __init__(self):

        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            'Random Forest': RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                random_state=42,
                n_jobs=-1
            ),

            'XG Boost': XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                eval_metric='mlogloss'
            )
        }

    def train(self, x_train, y_train):

        for model in self.models.values():
            model.fit(x_train, y_train)

        return self.models