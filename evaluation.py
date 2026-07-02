import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.preprocessing import label_binarize
import numpy as np


class ModelEvaluator:

    def evaluate(self, y_true, y_pred):

        return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    }

    def confusion_matrix_plot(
        self,
        models,
        x_test,
        y_test
    ):

        for name, model in models.items():

            y_pred = model.predict(x_test)

            cm = confusion_matrix(
                y_test,
                y_pred
            )

            plt.figure(figsize=(6,5))

            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='Blues'
            )

            plt.title(
                f'Confusion Matrix - {name}'
            )

            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.show()

    def roc_curve_plot(
        self,
        models,
        x_test,
        y_test,
        y_train
    ):

        y_test_bin = label_binarize(
            y_test,
            classes=np.unique(y_train)
        )

        for name, model in models.items():

            y_score = model.predict_proba(
                x_test
            )

            n_classes = y_test_bin.shape[1]

            plt.figure(figsize=(8,6))

            for i in range(n_classes):

                fpr, tpr, _ = roc_curve(
                    y_test_bin[:, i],
                    y_score[:, i]
                )

                roc_auc = auc(
                    fpr,
                    tpr
                )

                plt.plot(
                    fpr,
                    tpr,
                    label=f'Class {i} (AUC = {roc_auc:.3f})'
                )

            plt.plot(
                [0,1],
                [0,1],
                linestyle='--'
            )

            plt.xlabel(
                'False Positive Rate'
            )

            plt.ylabel(
                'True Positive Rate'
            )

            plt.title(
                f'ROC Curve - {name}'
            )

            plt.legend()
            plt.show()