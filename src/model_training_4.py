# src\model_training_4.py
#---------------------------


# src/model_training_4.py
# ---------------------------

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from xgboost import XGBRegressor

# Logger
from src.logger_1 import get_logger

# Custom Exception
from src.custom_exception_2 import CustomException


# Initializing logger
logger = get_logger(__name__)


class ModelTraining:

    def __init__(self, processed_data_path="artifacts/processed"):

        self.processed_data_path = processed_data_path

        self.model_dir = "artifacts/models"

        os.makedirs(self.model_dir, exist_ok=True)

        logger.info("Model directory created at %s", self.model_dir)
        logger.info("Model Training initialized successfully")

        self.models = {}
        self.trained_models = {}
        self.results_df = None
        self.best_model = None
        self.best_model_name = None

    # 1. Load processed data
    def load_data(self):

        try:

            logger.info("Loading processed data...")

            self.X_train = joblib.load(
                os.path.join(
                    self.processed_data_path,
                    "X_train.pkl"
                )
            )

            self.X_test = joblib.load(
                os.path.join(
                    self.processed_data_path,
                    "X_test.pkl"
                )
            )

            self.y_train = joblib.load(
                os.path.join(
                    self.processed_data_path,
                    "y_train.pkl"
                )
            )

            self.y_test = joblib.load(
                os.path.join(
                    self.processed_data_path,
                    "y_test.pkl"
                )
            )

            logger.info("Processed data loaded successfully")

        except Exception as e:

            logger.error("Error loading data: %s", e)

            raise CustomException(
                "Failed to load data for model training",
                e
            )

    # 2. Initialize and train models
    def train_model(self):

        try:

            logger.info("Starting model training...")

            self.models = {

                "Random Forest Regressor":
                    RandomForestRegressor(
                        n_estimators=100,
                        max_depth=10,
                        random_state=42,
                        n_jobs=-1
                    ),

                "Decision Tree Regressor":
                    DecisionTreeRegressor(
                        max_depth=10,
                        random_state=42
                    ),

                "Linear Regression":
                    LinearRegression(),

                "XGBoost Regressor":
                    XGBRegressor(
                        n_estimators=100,
                        learning_rate=0.1,
                        max_depth=5,
                        random_state=42,
                        n_jobs=-1,
                        objective="reg:squarederror"
                    ),

                "Gradient Boosting Regressor":
                    GradientBoostingRegressor(
                        n_estimators=100,
                        learning_rate=0.1,
                        max_depth=3,
                        random_state=42
                    )
            }

            self.trained_models = {}

            for model_name, model in self.models.items():

                logger.info("Training %s", model_name)

                model.fit(
                    self.X_train,
                    self.y_train
                )

                self.trained_models[model_name] = model

                # Save individual model
                model_filename = (
                    model_name.replace(" ", "_") + ".pkl"
                )

                joblib.dump(
                    model,
                    os.path.join(
                        self.model_dir,
                        model_filename
                    )
                )

                logger.info(
                    "%s trained and saved successfully",
                    model_name
                )

            logger.info("All models trained successfully")

        except Exception as e:

            logger.error("Error training models: %s", e)

            raise CustomException(
                "Failed to train models",
                e
            )

    # 3. Evaluate trained models
    def evaluate_model(self):

        try:

            logger.info("Starting model evaluation...")

            results = []

            for model_name, model in self.trained_models.items():

                # Predictions
                y_pred = model.predict(self.X_test)

                # Evaluation metrics
                r2 = r2_score(
                    self.y_test,
                    y_pred
                )

                mae = mean_absolute_error(
                    self.y_test,
                    y_pred
                )

                mse = mean_squared_error(
                    self.y_test,
                    y_pred
                )

                rmse = np.sqrt(mse)

                results.append({

                    "Model": model_name,

                    "r2_score": r2,

                    "mae": mae,

                    "mse": mse,

                    "rmse": rmse

                })

                logger.info("-----------------------------")
                logger.info("Model: %s", model_name)
                logger.info("R2 Score: %.4f", r2)
                logger.info("MAE: %.4f", mae)
                logger.info("MSE: %.4f", mse)
                logger.info("RMSE: %.4f", rmse)

            # Convert results into DataFrame
            self.results_df = pd.DataFrame(results)

            # Sort models by R2 score
            self.results_df = self.results_df.sort_values(
                by="r2_score",
                ascending=False
            )

            logger.info("Model evaluation completed successfully")

            print("\nModel Evaluation Results:")
            print(self.results_df.to_string(index=False))

            # Save evaluation results
            self.results_df.to_csv(
                os.path.join(
                    self.model_dir,
                    "model_evaluation_results.csv"
                ),
                index=False
            )

            logger.info("Evaluation results saved successfully")

        except Exception as e:

            logger.error("Error evaluating models: %s", e)

            raise CustomException(
                "Failed to evaluate models",
                e
            )

    # 4. Select best model
    def select_best_model(self):

        try:

            logger.info("Selecting best model...")

            if self.results_df is None or self.results_df.empty:
                raise ValueError("Model evaluation results are empty")

            # Select model with highest R2 score
            best_model_name = self.results_df.iloc[0]["Model"]

            self.best_model = self.trained_models[
                best_model_name
            ]

            self.best_model_name = best_model_name

            # Save best model
            joblib.dump(
                self.best_model,
                os.path.join(
                    self.model_dir,
                    "best_model.pkl"
                )
            )

            logger.info(
                "Best model selected: %s",
                best_model_name
            )

            print("\nBest Model:", best_model_name)

            return self.best_model

        except Exception as e:

            logger.error("Error selecting best model: %s", e)

            raise CustomException(
                "Error in selecting best model",
                e
            )

    # 5. Run complete model training pipeline
    def run(self):

        try:

            logger.info(
                "Starting complete model training pipeline"
            )

            # Load processed data
            self.load_data()

            # Train models
            self.train_model()

            # Evaluate models
            self.evaluate_model()

            # Select best model
            self.select_best_model()

            logger.info(
                "Model training pipeline completed successfully"
            )

            print("\n================================")
            print("MODEL TRAINING COMPLETED")
            print("================================")

            print(
                "Best Model:",
                self.best_model_name
            )

            print(
                "Model saved at:",
                os.path.join(
                    self.model_dir,
                    "best_model.pkl"
                )
            )

            return self.best_model

        except Exception as e:

            logger.error(
                "Error in model training pipeline: %s",
                e
            )

            raise CustomException(
                "Error in running model training pipeline",
                e
            )


# Main execution
if __name__ == "__main__":

    model_trainer = ModelTraining(
        processed_data_path="artifacts/processed"
    )

    model_trainer.run()

