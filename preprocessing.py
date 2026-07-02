import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def remove_strip(self, data):
        cleaned = data.astype(str).str.replace("_", "", regex=False).str.strip()
        cleaned = cleaned.replace({"": np.nan, "nan": np.nan})
        return pd.to_numeric(cleaned, errors="coerce")

    def data_parsing(self, data):

        def parse(x):
            if pd.isna(x):
                return np.nan

            m = re.match(
                r"(\d+)\s*Years?\s*and\s*(\d+)\s*Months?",
                str(x)
            )

            if not m:
                return np.nan

            years, months = int(m.group(1)), int(m.group(2))

            return years * 12 + months

        return data.apply(parse)

    def counter(self, data):

        def count(x):
            if pd.isna(x) or str(x).strip().lower() in (
                "not specified",
                ""
            ):
                return 0

            return len(str(x).split(","))

        return data.apply(count)

    def fit_transform(self, df):

        df = df.copy()

        df = df.drop(columns=["Unnamed: 0"])

        # numeric cleaning
        cols = [
            'Age',
            'Annual_Income',
            'Num_of_Loan',
            'Num_of_Delayed_Payment',
            'Changed_Credit_Limit',
            'Outstanding_Debt',
            'Amount_invested_monthly'
        ]

        for col in cols:
            df[col] = self.remove_strip(df[col])

        # categorical cleaning
        df["Occupation"] = df["Occupation"].replace(
            "_______",
            np.nan
        )

        df["Credit_Mix"] = df["Credit_Mix"].replace(
            "_",
            np.nan
        )

        df["Payment_Behaviour"] = df["Payment_Behaviour"].replace(
            "!@9#%8",
            np.nan
        )

        df["SSN"] = df["SSN"].replace(
            "#F%$D@*&8",
            np.nan
        )

        # invalid values
        df.loc[
            (df['Age'] < 0) | (df['Age'] > 100),
            'Age'
        ] = np.nan

        df.loc[
            (df['Num_Credit_Card'] < 0) |
            (df['Num_Credit_Card'] > 15),
            'Num_Credit_Card'
        ] = np.nan

        df.loc[
            (df['Num_Bank_Accounts'] < 0) |
            (df['Num_Bank_Accounts'] > 15),
            'Num_Bank_Accounts'
        ] = np.nan

        df.loc[
            (df['Num_of_Loan'] < 0) |
            (df['Num_of_Loan'] > 15),
            'Num_of_Loan'
        ] = np.nan

        df.loc[
            (df['Num_of_Delayed_Payment'] < 0) |
            (df['Num_of_Delayed_Payment'] > 30),
            'Num_of_Delayed_Payment'
        ] = np.nan

        # feature engineering
        df["Credit_History_Months"] = self.data_parsing(
            df["Credit_History_Age"]
        )

        df["Num_Loan_Types"] = self.counter(
            df["Type_of_Loan"]
        )

        df = df.drop(columns=["Credit_History_Age"])

        # numeric imputation
        imputation_method = {}

        for col in df.select_dtypes(include='number').columns:

            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outlier_pct = (
                ((df[col] < lower) | (df[col] > upper))
                .mean() * 100
            )

            if outlier_pct > 5:
                imputation_method[col] = 'median'
            else:
                imputation_method[col] = 'mean'

        for col, method in imputation_method.items():

            if method == 'median':

                group_fill = (
                    df.groupby('Customer_ID')[col]
                    .transform('median')
                )

                df[col] = df[col].fillna(group_fill)
                df[col] = df[col].fillna(df[col].median())

            else:

                group_fill = (
                    df.groupby('Customer_ID')[col]
                    .transform('mean')
                )

                df[col] = df[col].fillna(group_fill)
                df[col] = df[col].fillna(df[col].mean())

        # categorical imputation
        cat_cols = df.select_dtypes(
            include=['object', 'category']
        ).columns

        for col in cat_cols:

            if col not in [
                'Customer_ID',
                'Credit_Score',
                'Name',
                'SSN'
            ]:

                group_mode = (
                    df.groupby('Customer_ID')[col]
                    .transform(
                        lambda x:
                        x.mode().iloc[0]
                        if not x.mode().empty
                        else np.nan
                    )
                )

                df[col] = df[col].fillna(group_mode)

                if not df[col].mode().empty:
                    df[col] = df[col].fillna(
                        df[col].mode()[0]
                    )

        # drop columns
        df = df.drop(
            columns=[
                "Customer_ID",
                "Name",
                "SSN",
                "Type_of_Loan",
                "Month",
                "ID"
            ],
            errors="ignore"
        )

        # encoding
        df['Credit_Mix'] = df['Credit_Mix'].map({
            'Bad': 0,
            'Standard': 1,
            'Good': 2
        })

        df['Credit_Score'] = df['Credit_Score'].map({
            'Poor': 0,
            'Standard': 1,
            'Good': 2
        })

        ohe_cols = [
            'Occupation',
            'Payment_of_Min_Amount',
            'Payment_Behaviour'
        ]

        df = pd.get_dummies(
            df,
            columns=ohe_cols,
            dtype=int
        )

        # scaling
        self.feature_columns = df.columns.drop("Credit_Score")

        df[self.feature_columns] = self.scaler.fit_transform(df[self.feature_columns])

        return df
    def transform(self, df):

        df = df.copy()

        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        # numeric cleaning
        cols = [
            'Age',
            'Annual_Income',
            'Num_of_Loan',
            'Num_of_Delayed_Payment',
            'Changed_Credit_Limit',
            'Outstanding_Debt',
            'Amount_invested_monthly'
        ]

        for col in cols:
            if col in df.columns:
                df[col] = self.remove_strip(df[col])

        # feature engineering
        if "Credit_History_Age" in df.columns:

            df["Credit_History_Months"] = self.data_parsing(
                df["Credit_History_Age"]
            )

            df = df.drop(
                columns=["Credit_History_Age"]
            )

        if "Type_of_Loan" in df.columns:

            df["Num_Loan_Types"] = self.counter(
                df["Type_of_Loan"]
            )

        # drop unused columns
        df = df.drop(
            columns=[
                "Customer_ID",
                "Name",
                "SSN",
                "Type_of_Loan",
                "Month",
                "ID"
            ],
            errors="ignore"
        )

        # encoding
        if "Credit_Mix" in df.columns:

            df["Credit_Mix"] = df["Credit_Mix"].map({
                "Bad": 0,
                "Standard": 1,
                "Good": 2
            })

        ohe_cols = [
            "Occupation",
            "Payment_of_Min_Amount",
            "Payment_Behaviour"
        ]

        df = pd.get_dummies(
            df,
            columns=ohe_cols,
            dtype=int
        )

        # samakan kolom dengan training
        df = df.reindex(
            columns=self.feature_columns,
            fill_value=0
        )

        # scaling pakai scaler lama
        df[self.feature_columns] = self.scaler.transform(
            df[self.feature_columns]
        )

        return df