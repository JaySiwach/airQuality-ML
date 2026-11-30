# src/model_training_4.py
# ---------------------------
import os
import joblib
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.xgboost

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


# Initialize logger
logger = get_logger(__name__)


class ModelTraining:

    def __init__(self, processed_data_path="artifacts/processed"):

        self.processed_data_path = processed_data_path
        self.model_dir = "artifacts/models"

        os.makedirs(self.model_dir, exist_ok=True)

        logger.info(
            "Model directory created at %s",
            self.model_dir
        )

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

            logger.exception("Error loading processed data")

            raise CustomException(
                "Failed to load data for model training",
                e
            )

    # 2. Initialize regression models
    def initialize_models(self):

        try:

            logger.info("Initializing regression models...")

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

            logger.info(
                "All regression models initialized successfully"
            )

        except Exception as e:

            logger.exception("Error initializing models")

            raise CustomException(
                "Failed to initialize models",
                e
            )

    # 3. Train models
    def train_model(self):

        try:

            logger.info("Starting model training...")

            self.trained_models = {}

            for model_name, model in self.models.items():

                logger.info("Training %s", model_name)

                with mlflow.start_run(
                    run_name=model_name,
                    nested=True
                ):

                    # Train model
                    model.fit(
                        self.X_train,
                        self.y_train
                    )

                    self.trained_models[model_name] = model

                    # Log parameters
                    mlflow.log_param(
                        "model_name",
                        model_name
                    )

                    mlflow.log_params(
                        model.get_params()
                    )

                    # Save model locally
                    model_filename = (
                        model_name.replace(" ", "_") + ".pkl"
                    )

                    model_path = os.path.join(
                        self.model_dir,
                        model_filename
                    )

                    joblib.dump(
                        model,
                        model_path
                    )

                    # Log model with correct MLflow flavor
                    if isinstance(model, XGBRegressor):

                        mlflow.xgboost.log_model(
                            model,
                            name="model"
                        )

                    else:

                        mlflow.sklearn.log_model(
                            model,
                            name="model",
                            skops_trusted_types=[
                                "sklearn.tree._tree.Tree"
                            ]
                        )

                    logger.info(
                        "%s trained and saved successfully",
                        model_name
                    )

            logger.info("All models trained successfully")

        except Exception as e:

            logger.exception("Error training models")

            raise CustomException(
                "Failed to train models",
                e
            )

    # 4. Evaluate trained models
    def evaluate_model(self):

        try:

            logger.info("Starting model evaluation...")

            results = []

            for model_name, model in self.trained_models.items():

                logger.info("Evaluating %s", model_name)

                # Predictions
                y_pred = model.predict(self.X_test)

                # Calculate metrics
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

                # Store results
                results.append({

                    "Model": model_name,

                    "r2_score": r2,

                    "mae": mae,

                    "mse": mse,

                    "rmse": rmse

                })

                # Log evaluation metrics in a separate run
                with mlflow.start_run(
                    run_name=f"{model_name}_Evaluation",
                    nested=True
                ):

                    mlflow.log_param(
                        "model_name",
                        model_name
                    )

                    mlflow.log_metrics({

                        "r2_score": float(r2),

                        "mae": float(mae),

                        "mse": float(mse),

                        "rmse": float(rmse)

                    })

                # Logger output
                logger.info("-----------------------------")

                logger.info("Model: %s", model_name)

                logger.info("R2 Score: %.4f", r2)

                logger.info("MAE: %.4f", mae)

                logger.info("MSE: %.4f", mse)

                logger.info("RMSE: %.4f", rmse)

            # Create DataFrame
            self.results_df = pd.DataFrame(results)

            # Sort by R2 score
            self.results_df = self.results_df.sort_values(
                by="r2_score",
                ascending=False
            ).reset_index(drop=True)

            # Save evaluation results
            results_path = os.path.join(
                self.model_dir,
                "model_evaluation_results.csv"
            )

            self.results_df.to_csv(
                results_path,
                index=False
            )

            logger.info(
                "Model evaluation completed successfully"
            )

            logger.info(
                "Evaluation results saved successfully"
            )

            print("\nModel Evaluation Results:")

            print(
                self.results_df.to_string(index=False)
            )

        except Exception as e:

            logger.exception("Error evaluating models")

            raise CustomException(
                "Failed to evaluate models",
                e
            )

    # 5. Select best model
    def select_best_model(self):

        try:

            logger.info("Selecting best model...")

            if self.results_df is None or self.results_df.empty:

                raise ValueError(
                    "Model evaluation results are empty"
                )

            # Select model with highest R2 score
            best_model_name = self.results_df.iloc[0]["Model"]

            self.best_model = self.trained_models[
                best_model_name
            ]

            self.best_model_name = best_model_name

            # Save best model locally
            best_model_path = os.path.join(
                self.model_dir,
                "best_model.pkl"
            )

            joblib.dump(
                self.best_model,
                best_model_path
            )

            # Save best model name
            with open(
                os.path.join(
                    self.model_dir,
                    "best_model_name.txt"
                ),
                "w",
                encoding="utf-8"
            ) as file:

                file.write(best_model_name)

            # Log best model information
            mlflow.log_param(
                "best_model_name",
                best_model_name
            )

            best_metrics = self.results_df.iloc[0]

            mlflow.log_metrics({

                "best_r2_score": float(
                    best_metrics["r2_score"]
                ),

                "best_mae": float(
                    best_metrics["mae"]
                ),

                "best_mse": float(
                    best_metrics["mse"]
                ),

                "best_rmse": float(
                    best_metrics["rmse"]
                )

            })

            logger.info(
                "Best model selected: %s",
                best_model_name
            )

            print("\nBest Model:", best_model_name)

            print(
                "Best R2 Score:",
                round(best_metrics["r2_score"], 4)
            )

            return self.best_model

        except Exception as e:

            logger.exception("Error selecting best model")

            raise CustomException(
                "Error in selecting best model",
                e
            )

    # 6. Run complete training pipeline
    def run(self):

        try:

            logger.info(
                "Starting complete model training pipeline"
            )

            # Load processed data
            self.load_data()

            # Initialize models
            self.initialize_models()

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

            logger.exception(
                "Error in model training pipeline"
            )

            raise CustomException(
                "Error in running model training pipeline",
                e
            )


# 7. Main execution
if __name__ == "__main__":

    try:

        # Set MLflow experiment
        mlflow.set_experiment(
            "Air_Quality_Prediction"
        )

        # Start parent MLflow run
        with mlflow.start_run(
            run_name="Air_Quality_Model_Training"
        ):

            model_trainer = ModelTraining(
                processed_data_path="artifacts/processed"
            )

            model_trainer.run()

    except Exception as e:
        logger.exception("Main execution failed")
        raise CustomException("Model training failed", e)
