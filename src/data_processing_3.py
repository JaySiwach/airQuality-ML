# src\data_processing_3.py
#---------------------------
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
# src\logger_1.py
from src.logger_1 import get_logger
# src\custom_exception_2.py
from src.custom_exception_2 import CustomException


# Initializing the logger
logger = get_logger(__name__)


class DataProcessor: 

    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.data = None

        # Store processed data in artifacts folder
        self.processed_data_path = output_path
        os.makedirs(self.processed_data_path, exist_ok=True)

    # Load dataset
    def load_data(self):
        """
        Load data from CSV file.
        """
        try:
            self.data = pd.read_csv(self.input_path)
            logger.info(f"Data loaded from {self.input_path}")

        except Exception as e:
            logger.error(e)
            raise CustomException("Error in loading data", e)

    # Handle missing values
    def handle_missing_values(self):
        """
        Handle missing values using median imputation.
        """
        try:
            cols = [
                'pollutant_min',
                'pollutant_max',
                'pollutant_avg'
            ]

            for col in cols:
                self.data[col] = self.data[col].fillna(
                    self.data[col].median()
                )

            logger.info("Missing values handled successfully")

        except Exception as e:
            logger.error(e)
            raise CustomException("Error in handling missing values", e)

    # Convert categorical features to numerical
    def convert_categorical_features(self):
        """
        Convert categorical features into numerical values
        using Label Encoding.
        """
        try:
            numerical_features = self.data.select_dtypes(
                include=['int64', 'float64']
            ).columns.tolist()

            categorical_features = self.data.select_dtypes(
                include=['object', 'str', 'category']
            ).columns.tolist()

            logger.info("Numerical Features: %s", numerical_features)
            logger.info("Categorical Features: %s", categorical_features)

            le = LabelEncoder()

            for col in categorical_features:
                self.data[col] = le.fit_transform(
                    self.data[col].astype(str)
                )

            logger.info("Categorical features converted successfully")

        except Exception as e:
            logger.error(e)
            raise CustomException(
                "Error in converting categorical features", e
            )

    # Handle outliers using IQR method
    def handle_outliers(self):
        """
        Handle outliers using IQR method (capping).
        """
        try:
            outlier_cols = [
                'longitude',
                'pollutant_min',
                'pollutant_max',
                'pollutant_avg'
            ]

            for col in outlier_cols:
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)

                IQR = Q3 - Q1

                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                self.data[col] = self.data[col].clip(
                    lower=lower_bound,
                    upper=upper_bound
                )

            logger.info("Outliers handled using IQR method")

        except Exception as e:
            logger.error(e)
            raise CustomException("Error in handling outliers", e)

    # Handle multicollinearity
    def handle_multicollinearity(self):
        """
        Calculate Variance Inflation Factor (VIF)
        to identify multicollinearity.
        """
        try:
            vif_features = [
                'latitude',
                'longitude',
                'pollutant_min',
                'pollutant_max'
            ]

            X = add_constant(self.data[vif_features])

            vif_data = pd.DataFrame()

            vif_data['Feature'] = X.columns

            vif_data['VIF'] = [
                variance_inflation_factor(X.values, i)
                for i in range(X.shape[1])
            ]

            logger.info("VIF Data:\n%s", vif_data)

        except Exception as e:
            logger.error(e)
            raise CustomException(
                "Error in handling multicollinearity", e
            )

    # Define features and target
    def define_features_target(self):
        """
        Define independent features (X) and dependent target (y).
        """
        try:
            X = self.data.drop(columns=['pollutant_avg'])
            y = self.data['pollutant_avg']

            logger.info("Features and target defined successfully")

            return X, y

        except Exception as e:
            logger.error(e)
            raise CustomException(
                "Error in defining features and target", e
            )

    # Split dataset into training and testing sets
    def split_data(self):
        """
        Split dataset into training and testing sets
        and save each split as a separate PKL file.
        """
        try:
            X, y = self.define_features_target()

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            # Save each split separately
            joblib.dump(
                X_train,
                f"{self.processed_data_path}/X_train.pkl"
            )

            joblib.dump(
                X_test,
                f"{self.processed_data_path}/X_test.pkl"
            )

            joblib.dump(
                y_train,
                f"{self.processed_data_path}/y_train.pkl"
            )

            joblib.dump(
                y_test,
                f"{self.processed_data_path}/y_test.pkl"
            )

            logger.info("Split data saved successfully")

            return X_train, X_test, y_train, y_test

        except Exception as e:
            logger.error(e)
            raise CustomException("Error in splitting data", e)

    # Standardize features
    def standardize_features(self, X_train, X_test):
        """
        Standardize training and testing features using StandardScaler.
        """
        try:
            # Fill missing values using training data means
            means = X_train.mean()

            X_train = X_train.fillna(means)
            X_test = X_test.fillna(means)

            # Remove constant columns based on training data
            selected_cols = X_train.columns[
                X_train.nunique() > 1
            ]

            X_train = X_train[selected_cols]
            X_test = X_test[selected_cols]

            # Apply standardization
            scaler = StandardScaler()

            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Save scaler
            joblib.dump(
                scaler,
                f"{self.processed_data_path}/scaler.pkl"
            )

            logger.info("Features standardized successfully")

            return X_train_scaled, X_test_scaled

        except Exception as e:
            logger.error(e)
            raise CustomException(
                "Error in standardizing features", e
            )

    # Run the complete data processing pipeline
    def run(self):
        """
        Execute the complete data processing pipeline.
        """
        try:
            self.load_data()

            self.handle_missing_values()

            self.convert_categorical_features()

            self.handle_outliers()

            self.handle_multicollinearity()

            # Split dataset
            X_train, X_test, y_train, y_test = self.split_data()

            # Standardize features
            X_train_scaled, X_test_scaled = self.standardize_features(
                X_train,
                X_test
            )

            # Save scaled features
            joblib.dump(
                X_train_scaled,
                f"{self.processed_data_path}/X_train_scaled.pkl"
            )

            joblib.dump(
                X_test_scaled,
                f"{self.processed_data_path}/X_test_scaled.pkl"
            )

            logger.info(
                "Data processing pipeline completed successfully"
            )

            return (
                X_train_scaled,
                X_test_scaled,
                y_train,
                y_test
            )

        except Exception as e:
            logger.error(e)
            raise CustomException(
                "Error in running data processing pipeline", e
            )

if __name__ == "__main__":
    input_path = "artifacts/raw/airQuality.csv"
    output_path = "artifacts/processed"
    data_processor = DataProcessor(input_path, output_path)
    data_processor.run()