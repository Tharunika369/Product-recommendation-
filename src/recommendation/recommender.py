import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
import implicit
import joblib
import os

class ProductRecommender:
    """
    A recommendation system for products using both collaborative filtering
    and content-based approaches.
    """
    
    def __init__(self, df: pd.DataFrame, 
                 user_col: str = 'user_id',
                 item_col: str = 'product_id',
                 rating_col: str = 'rating',
                 category_col: str = 'category',
                 description_col: str = 'description'):
        """
        Initialize the ProductRecommender with transaction data.
        
        Args:
            df: DataFrame containing user-item interactions
            user_col: Name of the user ID column
            item_col: Name of the item/product ID column
            rating_col: Name of the rating/score column
            category_col: Name of the category column
            description_col: Name of the product description column
        """
        self.df = df.copy()
        self.user_col = user_col
        self.item_col = item_col
        self.rating_col = rating_col
        self.category_col = category_col
        self.description_col = description_col
        
        # Initialize models
        self.cf_model = None
        self.cb_model = None
        self.item_similarity = None
        self.user_item_matrix = None
        self.item_features = None
        self.vectorizer = None
        
    def _prepare_collaborative_data(self) -> Tuple[csr_matrix, Dict, Dict]:
        """
        Prepare data for collaborative filtering by creating a user-item matrix.
        
        Returns:
            Tuple of (user_item_matrix, user_mapping, item_mapping)
        """
        # Create mappings for user and item IDs to matrix indices
        unique_users = self.df[self.user_col].unique()
        unique_items = self.df[self.item_col].unique()
        
        user_mapping = {user_id: idx for idx, user_id in enumerate(unique_users)}
        item_mapping = {item_id: idx for idx, item_id in enumerate(unique_items)}
        
        # Create inverse mappings
        self.user_inv_mapping = {v: k for k, v in user_mapping.items()}
        self.item_inv_mapping = {v: k for k, v in item_mapping.items()}
        
        # Create user-item matrix
        user_indices = [user_mapping[user] for user in self.df[self.user_col]]
        item_indices = [item_mapping[item] for item in self.df[self.item_col]]
        
        if self.rating_col in self.df.columns:
            ratings = self.df[self.rating_col].values
        else:
            # If no explicit ratings, use binary (purchase/no purchase)
            ratings = np.ones(len(self.df))
        
        # Create sparse matrix
        user_item_matrix = csr_matrix(
            (ratings, (user_indices, item_indices)),
            shape=(len(unique_users), len(unique_items))
        )
        
        return user_item_matrix, user_mapping, item_mapping
    
    def train_collaborative_filtering(self, factors: int = 50, 
                                   regularization: float = 0.01,
                                   iterations: int = 20) -> implicit.als.AlternatingLeastSquares:
        """
        Train a collaborative filtering model using Alternating Least Squares.
        
        Args:
            factors: Number of latent factors
            regularization: Regularization parameter
            iterations: Number of iterations
            
        Returns:
            Trained ALS model
        """
        # Prepare data
        user_item_matrix, _, _ = self._prepare_collaborative_data()
        self.user_item_matrix = user_item_matrix
        
        # Initialize and train model
        model = implicit.als.AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42
        )
        
        # ALS requires item-user matrix for training
        model.fit(user_item_matrix.T)
        
        self.cf_model = model
        return model
    
    def train_content_based(self, max_features: int = 1000) -> np.ndarray:
        """
        Train a content-based recommendation model using TF-IDF.
        
        Args:
            max_features: Maximum number of features for TF-IDF
            
        Returns:
            Item similarity matrix
        """
        if self.description_col not in self.df.columns:
            raise ValueError(f"Description column '{self.description_col}' not found in data")
        
        # Get unique items and their descriptions
        item_descriptions = self.df[[self.item_col, self.description_col]].drop_duplicates()
        
        # Create TF-IDF features
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=max_features)
        tfidf_matrix = self.vectorizer.fit_transform(item_descriptions[self.description_col])
        
        # Calculate cosine similarity between items
        self.item_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        # Create item to index mapping
        self.item_to_idx = {item: idx for idx, item in enumerate(item_descriptions[self.item_col])}
        self.idx_to_item = {v: k for k, v in self.item_to_idx.items()}
        
        return self.item_similarity
    
    def get_collaborative_recommendations(self, user_id: Union[int, str], k: int = 10) -> List[Tuple[Union[int, str], float]]:
        """
        Get recommendations for a user using collaborative filtering.
        
        Args:
            user_id: ID of the user
            k: Number of recommendations to return
            
        Returns:
            List of (item_id, score) tuples
        """
        if self.cf_model is None:
            raise ValueError("Collaborative filtering model not trained. Call train_collaborative_filtering first.")
        
        # Get user index
        user_idx = [v for k, v in self.user_mapping.items() if k == user_id]
        if not user_idx:
            return []
        user_idx = user_idx[0]
        
        # Get recommendations
        item_indices, scores = self.cf_model.recommend(
            user_idx,
            self.user_item_matrix[user_idx],
            N=k,
            filter_already_liked_items=True
        )
        
        # Map back to original item IDs
        recommendations = [
            (self.item_inv_mapping[idx], score) 
            for idx, score in zip(item_indices, scores)
        ]
        
        return recommendations
    
    def get_content_based_recommendations(self, item_id: Union[int, str], k: int = 10) -> List[Tuple[Union[int, str], float]]:
        """
        Get similar items using content-based filtering.
        
        Args:
            item_id: ID of the item to find similar items for
            k: Number of recommendations to return
            
        Returns:
            List of (item_id, similarity_score) tuples
        """
        if self.item_similarity is None:
            raise ValueError("Content-based model not trained. Call train_content_based first.")
        
        # Get item index
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        
        # Get most similar items
        similar_indices = np.argsort(self.item_similarity[item_idx])[::-1][1:k+1]
        similar_items = [
            (self.idx_to_item[idx], float(self.item_similarity[item_idx][idx]))
            for idx in similar_indices
        ]
        
        return similar_items
    
    def hybrid_recommend(self, user_id: Union[int, str], item_id: Union[int, str], 
                        k: int = 10, cf_weight: float = 0.5) -> List[Tuple[Union[int, str], float]]:
        """
        Get hybrid recommendations combining collaborative and content-based filtering.
        
        Args:
            user_id: ID of the user
            item_id: ID of the item (for content-based)
            k: Number of recommendations to return
            cf_weight: Weight for collaborative filtering (0-1)
            
        Returns:
            List of (item_id, combined_score) tuples
        """
        # Get recommendations from both models
        cf_recs = dict(self.get_collaborative_recommendations(user_id, k * 2) or [])
        cb_recs = dict(self.get_content_based_recommendations(item_id, k * 2) or [])
        
        # Combine scores
        all_items = set(cf_recs.keys()).union(set(cb_recs.keys()))
        
        combined_scores = []
        for item in all_items:
            cf_score = cf_recs.get(item, 0.0)
            cb_score = cb_recs.get(item, 0.0)
            combined = (cf_weight * cf_score) + ((1 - cf_weight) * cb_score)
            combined_scores.append((item, combined))
        
        # Sort by combined score and return top k
        combined_scores.sort(key=lambda x: x[1], reverse=True)
        return combined_scores[:k]
    
    def save_models(self, dir_path: str = '../models') -> Dict[str, str]:
        """
        Save trained models to disk.
        
        Args:
            dir_path: Directory to save models
            
        Returns:
            Dictionary mapping model names to file paths
        """
        os.makedirs(dir_path, exist_ok=True)
        saved_paths = {}
        
        # Save collaborative filtering model
        if self.cf_model is not None:
            cf_path = os.path.join(dir_path, 'collaborative_filtering.npz')
            self.cf_model.save(cf_path)
            saved_paths['collaborative_filtering'] = cf_path
        
        # Save content-based model and vectorizer
        if self.vectorizer is not None and self.item_similarity is not None:
            cb_path = os.path.join(dir_path, 'content_based')
            os.makedirs(cb_path, exist_ok=True)
            
            # Save vectorizer
            joblib.dump(self.vectorizer, os.path.join(cb_path, 'tfidf_vectorizer.joblib'))
            
            # Save similarity matrix
            np.save(os.path.join(cb_path, 'item_similarity.npy'), self.item_similarity)
            
            # Save mappings
            joblib.dump({
                'item_to_idx': self.item_to_idx,
                'idx_to_item': self.idx_to_item
            }, os.path.join(cb_path, 'mappings.joblib'))
            
            saved_paths['content_based'] = cb_path
        
        return saved_paths
    
    def load_models(self, model_paths: Dict[str, str]) -> None:
        """
        Load trained models from disk.
        
        Args:
            model_paths: Dictionary mapping model names to file paths
        """
        # Load collaborative filtering model
        if 'collaborative_filtering' in model_paths:
            self.cf_model = implicit.als.AlternatingLeastSquares()
            self.cf_model = self.cf_model.load(model_paths['collaborative_filtering'])
        
        # Load content-based model
        if 'content_based' in model_paths:
            cb_path = model_paths['content_based']
            self.vectorizer = joblib.load(os.path.join(cb_path, 'tfidf_vectorizer.joblib'))
            self.item_similarity = np.load(os.path.join(cb_path, 'item_similarity.npy'))
            
            # Load mappings
            mappings = joblib.load(os.path.join(cb_path, 'mappings.joblib'))
            self.item_to_idx = mappings['item_to_idx']
            self.idx_to_item = mappings['idx_to_item']
