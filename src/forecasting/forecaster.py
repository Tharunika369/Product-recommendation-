import numpy as np
import pandas as pd
from typing import Dict, Tuple, Union, Optional
import os
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

class SalesForecaster:
    """A class for training and evaluating sales forecasting models."""
    
    def __init__(self, model_dir: str = '../models'):
        """
        Initialize the SalesForecaster.
        
        Args:
            model_dir: Directory to save trained models
        """
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.models = {}
        self.scalers = {}
    
    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'R2': r2_score(y_true, y_pred)
        }
        return metrics
    
    def train_linear_regression(self, X_train: np.ndarray, y_train: np.ndarray, 
                              **kwargs) -> LinearRegression:
        """
        Train a linear regression model.
        
        Args:
            X_train: Training features
            y_train: Training target
            **kwargs: Additional arguments for LinearRegression
            
        Returns:
            Trained LinearRegression model
        """
        model = LinearRegression(**kwargs)
        model.fit(X_train, y_train)
        self.models['linear_regression'] = model
        return model
    
    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                          n_estimators: int = 100, random_state: int = 42,
                          **kwargs) -> RandomForestRegressor:
        """
        Train a random forest regressor.
        
        Args:
            X_train: Training features
            y_train: Training target
            n_estimators: Number of trees in the forest
            random_state: Random seed
            **kwargs: Additional arguments for RandomForestRegressor
            
        Returns:
            Trained RandomForestRegressor model
        """
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            **kwargs
        )
        model.fit(X_train, y_train)
        self.models['random_forest'] = model
        return model
    
    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: Optional[np.ndarray] = None,
                  y_val: Optional[np.ndarray] = None,
                  lstm_units: int = 50, dropout_rate: float = 0.2,
                  epochs: int = 50, batch_size: int = 32,
                  patience: int = 10) -> tf.keras.Model:
        """
        Train an LSTM model for time series forecasting.
        
        Args:
            X_train: Training features (samples, timesteps, features)
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate
            epochs: Number of training epochs
            batch_size: Batch size
            patience: Patience for early stopping
            
        Returns:
            Trained LSTM model
        """
        # Reshape input to be 3D [samples, timesteps, features] if not already
        if len(X_train.shape) == 2:
            X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
        
        # Build model
        model = Sequential([
            LSTM(lstm_units, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
            Dropout(dropout_rate),
            LSTM(lstm_units, return_sequences=False),
            Dropout(dropout_rate),
            Dense(1)
        ])
        
        # Compile model
        model.compile(optimizer='adam', loss='mse')
        
        # Define callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            ModelCheckpoint(
                os.path.join(self.model_dir, 'lstm_best_model.h5'),
                monitor='val_loss',
                save_best_only=True,
                mode='min'
            )
        ]
        
        # Train model
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks if validation_data is not None else None,
            verbose=1
        )
        
        self.models['lstm'] = model
        return model
    
    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using a trained model.
        
        Args:
            model_name: Name of the model to use
            X: Input features
            
        Returns:
            Model predictions
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Train the model first.")
        
        model = self.models[model_name]
        
        # Handle LSTM input shape
        if model_name == 'lstm' and len(X.shape) == 2:
            X = X.reshape((X.shape[0], 1, X.shape[1]))
        
        return model.predict(X).flatten()
    
    def save_model(self, model_name: str, filename: Optional[str] = None) -> str:
        """
        Save a trained model to disk.
        
        Args:
            model_name: Name of the model to save
            filename: Output filename (optional)
            
        Returns:
            Path to the saved model
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        
        if filename is None:
            filename = f"{model_name}.joblib"
        
        if not filename.endswith(('.h5', '.hdf5')) and hasattr(self.models[model_name], 'save'):
            # For Keras models
            model_path = os.path.join(self.model_dir, filename)
            self.models[model_name].save(model_path)
        else:
            # For scikit-learn models
            model_path = os.path.join(self.model_dir, filename)
            joblib.dump(self.models[model_name], model_path)
        
        return model_path
    
    def load_model(self, model_name: str, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            model_name: Name to assign to the loaded model
            filepath: Path to the saved model
            
        Returns:
            Loaded model
        """
        if filepath.endswith(('.h5', '.hdf5')):
            # For Keras models
            model = tf.keras.models.load_model(filepath)
        else:
            # For scikit-learn models
            model = joblib.load(filepath)
        
        self.models[model_name] = model
        return model
