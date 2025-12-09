# Sales Forecasting, Product Recommendation & Data Analytics System

A comprehensive system for sales forecasting, product recommendations, and data analytics. This system helps businesses analyze sales trends, predict future sales, and provide personalized product recommendations to customers.

## Features

- **Data Analytics**:
  - Sales trend analysis
  - Seasonal pattern detection
  - Product popularity analysis
  - Customer segmentation
  - Interactive visualizations

- **Sales Forecasting**:
  - Multiple ML models (Linear Regression, Random Forest, LSTM)
  - Time-series analysis
  - Model evaluation metrics (MAE, MSE, RMSE, R²)

- **Recommendation System**:
  - Collaborative filtering
  - Content-based recommendations
  - Hybrid recommendation approach

## Project Structure

```
SalesForecastingSystem/
├── data/                    # Raw and processed data files
│   ├── sales_data.csv       # Sample transaction data
│   ├── products.csv         # Product catalog
│   └── customers.csv        # Customer information
├── notebooks/               # Jupyter notebooks
│   └── main.ipynb           # Main analysis and demonstration notebook
├── src/                     # Source code
│   ├── data_preprocessing/  # Data cleaning and preparation
│   ├── data_analytics/      # EDA and visualization
│   ├── models/              # Model definitions
│   ├── forecasting/         # Sales forecasting models
│   └── recommendation/      # Recommendation system
├── models/                  # Trained model files
├── outputs/                 # Output files and predictions
├── utils/                   # Utility functions
├── tests/                   # Unit tests
└── requirements.txt         # Python dependencies
```

## Getting Started

### Prerequisites

- Python 3.8+
- pip (Python package manager)
- Jupyter Notebook/Lab (for running notebooks)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/sales-forecasting-system.git
   cd sales-forecasting-system
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Generate sample data (if needed):
   ```bash
   python data/generate_sample_data.py
   ```

### Usage

1. Start Jupyter Notebook/Lab:
   ```bash
   jupyter lab
   ```

2. Open `notebooks/main.ipynb` and run the cells to:
   - Perform exploratory data analysis
   - Train forecasting models
   - Generate product recommendations
   - Visualize results

## Data Format

The system expects the following CSV files in the `data/` directory:

1. **sales_data.csv**:
   - `transaction_id`: Unique transaction ID
   - `order_date`: Date of the order (YYYY-MM-DD)
   - `customer_id`: Customer identifier
   - `product_id`: Product identifier
   - `quantity`: Number of items sold
   - `unit_price`: Price per unit
   - `sales_amount`: Total sales amount
   - `discount`: Applied discount (0-1)
   - `rating`: Customer rating (1-5)
   - `category`: Product category

2. **products.csv**:
   - `product_id`: Unique product ID
   - `product_name`: Name of the product
   - `category`: Product category
   - `price`: Selling price
   - `cost`: Cost price
   - `description`: Product description

3. **customers.csv**:
   - `customer_id`: Unique customer ID
   - `first_name`: Customer's first name
   - `last_name`: Customer's last name
   - `email`: Customer email
   - `join_date`: Date when customer joined
   - `loyalty_score`: Customer loyalty score (0-1)

## Model Training

### Sales Forecasting

Train a sales forecasting model:

```python
from src.forecasting.forecaster import SalesForecaster
from src.data_preprocessing.preprocessor import DataPreprocessor

# Initialize and prepare data
preprocessor = DataPreprocessor()
X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)

# Initialize and train model
forecaster = SalesForecaster()
model = forecaster.train_random_forest(X_train, y_train)

# Make predictions
y_pred = forecaster.predict('random_forest', X_test)

# Evaluate performance
metrics = forecaster.evaluate(y_test, y_pred)
print(metrics)
```

### Product Recommendations

Generate product recommendations:

```python
from src.recommendation.recommender import ProductRecommender

# Initialize and train recommender
recommender = ProductRecommender(df)
recommender.train_collaborative_filtering()
recommender.train_content_based()

# Get recommendations for a user
user_id = 'C00001'
recommendations = recommender.get_collaborative_recommendations(user_id, k=5)
print(f"Top 5 recommendations for user {user_id}:", recommendations)
```

## Testing

Run the test suite:

```bash
pytest tests/
```

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with ❤️ using Python
- Special thanks to the open-source community for the amazing libraries used in this project.
