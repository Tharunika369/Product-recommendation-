import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
from typing import List, Dict, Tuple

class SalesDataGenerator:
    """A class to generate synthetic sales data for testing and development."""
    
    def __init__(self, 
                 start_date: str = '2022-01-01',
                 end_date: str = '2023-12-31',
                 n_products: int = 100,
                 n_customers: int = 1000,
                 n_categories: int = 10,
                 random_seed: int = 42):
        """
        Initialize the data generator.
        
        Args:
            start_date: Start date for the data in 'YYYY-MM-DD' format
            end_date: End date for the data in 'YYYY-MM-DD' format
            n_products: Number of unique products
            n_customers: Number of unique customers
            n_categories: Number of product categories
            random_seed: Random seed for reproducibility
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.n_products = n_products
        self.n_customers = n_customers
        self.n_categories = n_categories
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Generate product catalog
        self.products = self._generate_products()
        
        # Generate customer base
        self.customers = self._generate_customers()
        
    def _generate_products(self) -> pd.DataFrame:
        """Generate product catalog with categories and prices."""
        categories = [f'Category_{i+1}' for i in range(self.n_categories)]
        
        products = []
        for i in range(self.n_products):
            category = np.random.choice(categories)
            price = np.random.uniform(5, 500)
            cost = price * np.random.uniform(0.3, 0.7)
            
            # Generate product description
            colors = ['Red', 'Blue', 'Green', 'Black', 'White', 'Silver', 'Gold']
            types = ['Pro', 'Standard', 'Lite', 'Premium', 'Basic']
            
            product_type = np.random.choice(types, p=[0.2, 0.3, 0.2, 0.2, 0.1])
            color = np.random.choice(colors)
            
            # Create a more realistic product name and description
            product_name = f"{category.split('_')[0]} {product_type} {i%10 + 1}"
            description = f"{color} {product_name} with premium features and 1-year warranty"
            
            products.append({
                'product_id': f'P{i:04d}',
                'product_name': product_name,
                'category': category,
                'price': round(price, 2),
                'cost': round(cost, 2),
                'description': description
            })
        
        return pd.DataFrame(products)
    
    def _generate_customers(self) -> pd.DataFrame:
        """Generate customer base with basic information."""
        first_names = ['John', 'Jane', 'Michael', 'Emily', 'David', 'Sarah', 'Robert', 'Lisa', 
                      'William', 'Emma', 'James', 'Olivia', 'Daniel', 'Sophia', 'Matthew']
        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Miller', 'Davis', 'Garcia',
                     'Rodriguez', 'Wilson', 'Martinez', 'Anderson', 'Taylor', 'Thomas', 'Hernandez']
        
        customers = []
        for i in range(self.n_customers):
            first = np.random.choice(first_names)
            last = np.random.choice(last_names)
            email = f"{first.lower()}.{last.lower()}{i%100}@example.com"
            
            customers.append({
                'customer_id': f'C{i:05d}',
                'first_name': first,
                'last_name': last,
                'email': email,
                'join_date': (self.start_date - timedelta(days=np.random.randint(30, 365))).strftime('%Y-%m-%d'),
                'loyalty_score': np.random.beta(2, 5)  # Most customers have lower loyalty scores
            })
        
        return pd.DataFrame(customers)
    
    def generate_transactions(self, n_transactions: int = 10000) -> pd.DataFrame:
        """
        Generate sales transactions data.
        
        Args:
            n_transactions: Number of transactions to generate
            
        Returns:
            DataFrame with transaction data
        """
        transactions = []
        date_range = (self.end_date - self.start_date).days
        
        # Add some seasonality patterns
        def get_seasonal_multiplier(date):
            # Weekly pattern (weekends are busier)
            weekday = date.weekday()
            weekly = 1.5 if weekday >= 5 else 1.0
            
            # Monthly pattern (end of month is busier)
            day_of_month = date.day
            monthly = 1.0 + (0.5 * (day_of_month > 25) + 0.3 * (day_of_month < 5))
            
            # Yearly seasonality (Q4 is busiest, Q1 is slowest)
            month = date.month
            if month in [11, 12]:  # Holiday season
                yearly = 2.0
            elif month in [6, 7, 8]:  # Summer
                yearly = 1.5
            else:
                yearly = 1.0
                
            return weekly * monthly * yearly
        
        # Generate transactions
        for _ in range(n_transactions):
            # Random date within range with some seasonality
            days_offset = np.random.randint(0, date_range)
            date = self.start_date + timedelta(days=days_offset)
            
            # Apply seasonality to transaction amount
            seasonal_mult = get_seasonal_multiplier(date)
            
            # Select random customer and product
            customer = self.customers.sample(1).iloc[0]
            product = self.products.sample(1).iloc[0]
            
            # Generate quantity (skewed towards lower quantities)
            quantity = int(np.random.pareto(2.5) + 1)
            
            # Calculate sales amount with some random variation
            base_price = product['price']
            discount = np.random.choice([0, 0.1, 0.15, 0.2, 0.25], 
                                      p=[0.5, 0.2, 0.15, 0.1, 0.05])
            
            final_price = base_price * (1 - discount) * seasonal_mult * np.random.uniform(0.9, 1.1)
            sales_amount = round(final_price * quantity, 2)
            
            # Generate a rating (1-5 stars, with most being 4-5)
            rating = min(5, max(1, int(np.random.normal(4.2, 0.8))))
            
            transactions.append({
                'transaction_id': f'T{len(transactions):06d}',
                'order_date': date.strftime('%Y-%m-%d'),
                'customer_id': customer['customer_id'],
                'product_id': product['product_id'],
                'quantity': quantity,
                'unit_price': round(final_price, 2),
                'sales_amount': sales_amount,
                'discount': discount,
                'rating': rating,
                'category': product['category']
            })
        
        # Create DataFrame and merge with product details
        df = pd.DataFrame(transactions)
        df = pd.merge(df, self.products, on='product_id', how='left')
        
        # Add some missing values (5% of rows)
        mask = np.random.rand(len(df)) < 0.05
        df.loc[mask, 'rating'] = np.nan
        
        return df

def generate_sample_data(
    output_dir: str = '../data',
    n_products: int = 100,
    n_customers: int = 1000,
    n_transactions: int = 10000,
    start_date: str = '2022-01-01',
    end_date: str = '2023-12-31',
    random_seed: int = 42
) -> Dict[str, str]:
    """
    Generate sample sales data and save to CSV files.
    
    Args:
        output_dir: Directory to save output files
        n_products: Number of unique products
        n_customers: Number of unique customers
        n_transactions: Number of transactions to generate
        start_date: Start date for transaction data
        end_date: End date for transaction data
        random_seed: Random seed for reproducibility
        
    Returns:
        Dictionary with paths to generated files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize generator
    generator = SalesDataGenerator(
        start_date=start_date,
        end_date=end_date,
        n_products=n_products,
        n_customers=n_customers,
        random_seed=random_seed
    )
    
    # Generate data
    transactions = generator.generate_transactions(n_transactions)
    products = generator.products
    customers = generator.customers
    
    # Save to CSV
    transactions_path = os.path.join(output_dir, 'sales_data.csv')
    products_path = os.path.join(output_dir, 'products.csv')
    customers_path = os.path.join(output_dir, 'customers.csv')
    
    transactions.to_csv(transactions_path, index=False)
    products.to_csv(products_path, index=False)
    customers.to_csv(customers_path, index=False)
    
    print(f"Generated {len(transactions)} transactions, {len(products)} products, and {len(customers)} customers.")
    
    return {
        'transactions': transactions_path,
        'products': products_path,
        'customers': customers_path
    }

if __name__ == "__main__":
    # Generate sample data when script is run directly
    generate_sample_data()
