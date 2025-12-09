import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from typing import Optional, List, Tuple
import os

class SalesAnalyzer:
    """A class for performing exploratory data analysis on sales data."""
    
    def __init__(self, df: pd.DataFrame, date_column: str = 'order_date', 
                 sales_column: str = 'sales_amount', category_column: str = 'category'):
        """
        Initialize the SalesAnalyzer with a pandas DataFrame.
        
        Args:
            df: Input DataFrame containing sales data
            date_column: Name of the date column
            sales_column: Name of the sales amount column
            category_column: Name of the category column
        """
        self.df = df.copy()
        self.date_column = date_column
        self.sales_column = sales_column
        self.category_column = category_column
        
        # Ensure date column is datetime
        if self.date_column in self.df.columns:
            self.df[self.date_column] = pd.to_datetime(self.df[self.date_column])
    
    def plot_sales_trend(self, freq: str = 'D', figsize: Tuple[int, int] = (14, 7)) -> None:
        """
        Plot the overall sales trend over time.
        
        Args:
            freq: Frequency for resampling ('D' for daily, 'W' for weekly, 'M' for monthly)
            figsize: Figure size (width, height)
        """
        plt.figure(figsize=figsize)
        
        # Resample data
        resampled = self.df.set_index(self.date_column)[self.sales_column].resample(freq).sum()
        
        # Plot
        plt.plot(resampled.index, resampled.values, label='Sales')
        
        # Add rolling mean for trend
        rolling_mean = resampled.rolling(window=7, min_periods=1).mean()
        plt.plot(rolling_mean.index, rolling_mean.values, 'r-', label='7-day Moving Average')
        
        plt.title(f'Sales Trend ({freq} Frequency)')
        plt.xlabel('Date')
        plt.ylabel('Sales Amount')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    def plot_seasonal_decomposition(self, freq: str = 'D', model: str = 'additive', 
                                  figsize: Tuple[int, int] = (14, 10)) -> None:
        """
        Perform and plot time series decomposition into trend, seasonality, and residuals.
        
        Args:
            freq: Frequency for resampling
            model: 'additive' or 'multiplicative' decomposition model
            figsize: Figure size (width, height)
        """
        # Resample data
        resampled = self.df.set_index(self.date_column)[self.sales_column].resample(freq).sum()
        
        # Handle missing values
        if resampled.isnull().any():
            resampled = resampled.fillna(method='ffill')
        
        # Perform decomposition
        result = seasonal_decompose(resampled, model=model, period=7 if freq == 'D' else 12)
        
        # Plot
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=figsize)
        
        result.observed.plot(ax=ax1, title='Observed')
        result.trend.plot(ax=ax2, title='Trend')
        result.seasonal.plot(ax=ax3, title='Seasonal')
        result.resid.plot(ax=ax4, title='Residual')
        
        plt.tight_layout()
        plt.show()
    
    def plot_category_sales(self, top_n: int = 10, figsize: Tuple[int, int] = (14, 7)) -> None:
        """
        Plot sales by category.
        
        Args:
            top_n: Number of top categories to display
            figsize: Figure size (width, height)
        """
        if self.category_column not in self.df.columns:
            print(f"Category column '{self.category_column}' not found in data")
            return
            
        category_sales = self.df.groupby(self.category_column)[self.sales_column].sum()
        top_categories = category_sales.nlargest(top_n)
        
        plt.figure(figsize=figsize)
        sns.barplot(x=top_categories.values, y=top_categories.index, palette='viridis')
        plt.title(f'Top {top_n} Categories by Sales')
        plt.xlabel('Total Sales')
        plt.ylabel('Category')
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_heatmap(self, figsize: Tuple[int, int] = (12, 10)) -> None:
        """
        Plot a correlation heatmap for numerical features.
        
        Args:
            figsize: Figure size (width, height)
        """
        # Select numerical columns
        numerical_cols = self.df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        if len(numerical_cols) < 2:
            print("Not enough numerical columns for correlation analysis")
            return
            
        # Calculate correlation matrix
        corr = self.df[numerical_cols].corr()
        
        # Plot heatmap
        plt.figure(figsize=figsize)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', center=0, 
                   fmt=".2f", linewidths=.5)
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.show()
    
    def plot_sales_distribution(self, figsize: Tuple[int, int] = (14, 6)) -> None:
        """
        Plot distribution of sales amounts.
        
        Args:
            figsize: Figure size (width, height)
        """
        plt.figure(figsize=figsize)
        
        plt.subplot(1, 2, 1)
        sns.histplot(self.df[self.sales_column], kde=True, bins=30)
        plt.title('Distribution of Sales Amounts')
        plt.xlabel('Sales Amount')
        
        plt.subplot(1, 2, 2)
        sns.boxplot(y=self.df[self.sales_column])
        plt.title('Boxplot of Sales Amounts')
        
        plt.tight_layout()
        plt.show()
    
    def generate_report(self, output_dir: str = 'reports/eda') -> None:
        """
        Generate a comprehensive EDA report with multiple visualizations.
        
        Args:
            output_dir: Directory to save the report
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate all plots
        self.plot_sales_trend()
        plt.savefig(os.path.join(output_dir, 'sales_trend.png'))
        plt.close()
        
        self.plot_seasonal_decomposition()
        plt.savefig(os.path.join(output_dir, 'seasonal_decomposition.png'))
        plt.close()
        
        if self.category_column in self.df.columns:
            self.plot_category_sales()
            plt.savefig(os.path.join(output_dir, 'category_sales.png'))
            plt.close()
        
        self.plot_correlation_heatmap()
        plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
        plt.close()
        
        self.plot_sales_distribution()
        plt.savefig(os.path.join(output_dir, 'sales_distribution.png'))
        plt.close()
        
        print(f"EDA report generated in {output_dir}")
