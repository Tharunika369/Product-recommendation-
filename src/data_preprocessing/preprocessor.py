import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

class DataPreprocessor:
    def __init__(self, config=None):
        """Initialize the data preprocessor with optional configuration."""
        self.config = config or {}
        self.preprocessor = None
        self.feature_columns = None
        self.target_column = 'sales_amount'
        
    def load_data(self, filepath):
        """Load data from a CSV file."""
        return pd.read_csv(filepath, parse_dates=['order_date'])
    
    def create_features(self, df):
        """Create time-based and other features from the raw data."""
        # Make a copy to avoid SettingWithCopyWarning
        df = df.copy()
        
        # Time-based features
        df['year'] = df['order_date'].dt.year
        df['month'] = df['order_date'].dt.month
        df['day_of_week'] = df['order_date'].dt.dayofweek
        df['day_of_month'] = df['order_date'].dt.day
        df['week_of_year'] = df['order_date'].dt.isocalendar().week
        
        # Lag features for time series
        for lag in [1, 7, 30]:  # 1 day, 1 week, 1 month lags
            df[f'sales_lag_{lag}'] = df.groupby('product_id')['sales_amount'].shift(lag)
        
        # Rolling window features
        for window in [7, 30]:  # 1 week, 1 month rolling windows
            df[f'sales_rolling_mean_{window}'] = df.groupby('product_id')['sales_amount'].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
            )
            df[f'sales_rolling_std_{window}'] = df.groupby('product_id')['sales_amount'].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).std()
            )
        
        # Drop rows with NaN values from lag features
        df = df.dropna()
        
        return df
    
    def prepare_data(self, df, test_size=0.2, random_state=42):
        """
        Prepare data for modeling by splitting into features and target,
        and then into train and test sets.
        """
        # Create features
        df = self.create_features(df)
        
        # Define features and target
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in data")
        
        # Get numerical and categorical features
        numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove target from features
        if self.target_column in numerical_features:
            numerical_features.remove(self.target_column)
        
        # Define preprocessing for numerical and categorical features
        numerical_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown='ignore')
        
        # Create column transformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        # Split data into features and target
        X = df.drop(columns=[self.target_column, 'order_date'], errors='ignore')
        y = df[self.target_column]
        
        # Store feature names for later use
        self.feature_columns = X.columns.tolist()
        
        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=False
        )
        
        # Fit and transform the training data
        X_train_processed = self.preprocessor.fit_transform(X_train)
        X_test_processed = self.preprocessor.transform(X_test)
        
        # Save the preprocessor for later use
        self.save_preprocessor()
        
        return X_train_processed, X_test_processed, y_train, y_test
    
    def save_preprocessor(self, path='models/preprocessor.joblib'):
        """Save the fitted preprocessor to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.preprocessor, path)
        
    def load_preprocessor(self, path='models/preprocessor.joblib'):
        """Load a pre-trained preprocessor from disk."""
        self.preprocessor = joblib.load(path)
        return self.preprocessor
    
    def preprocess_new_data(self, X):
        """Preprocess new data using the fitted preprocessor."""
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call prepare_data or load_preprocessor first.")
        return self.preprocessor.transform(X)
