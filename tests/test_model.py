"""
Unit tests for the machine learning model training and prediction functions.
"""

import unittest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import sys
import os

# Add src directory to path to import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from train_model import load_data, train_model, evaluate_model


class TestMLPipeline(unittest.TestCase):
    """Test cases for the ML pipeline functions."""
    
    def setUp(self):
        """Set up test data and configuration."""
        # Create sample data for testing
        X, y = make_classification(
            n_samples=100,
            n_features=10,
            n_redundant=0,
            n_informative=10,
            n_clusters_per_class=1,
            random_state=42
        )
        
        self.X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
        self.y = pd.Series(y)
        
        # Create mock config
        self.config = {
            'model': {
                'name': 'RandomForestClassifier',
                'params': {
                    'n_estimators': 10,
                    'max_depth': 5,
                    'random_state': 42,
                    'n_jobs': 1
                }
            },
            'training': {
                'test_size': 0.2
            },
            'data': {
                'random_state': 42
            }
        }
    
    def test_data_loading(self):
        """Test data loading functionality."""
        # Test that data has correct shape
        self.assertEqual(self.X.shape[1], 10)  # 10 features
        self.assertEqual(len(self.y), 100)  # 100 samples
        
        # Test that all features are numeric
        self.assertTrue(all(self.X.dtypes.apply(lambda x: np.issubdtype(x, np.number))))
        
        # Test that target is binary
        unique_targets = self.y.unique()
        self.assertEqual(len(unique_targets), 2)
        self.assertTrue(all(target in [0, 1] for target in unique_targets))
    
    def test_model_training(self):
        """Test model training functionality."""
        # Train model
        model = train_model(self.X, self.y, self.config)
        
        # Test that model is trained
        self.assertIsNotNone(model)
        self.assertIsInstance(model, RandomForestClassifier)
        
        # Test that model can make predictions
        predictions = model.predict(self.X.head(5))
        self.assertEqual(len(predictions), 5)
        self.assertTrue(all(pred in [0, 1] for pred in predictions))
    
    def test_model_evaluation(self):
        """Test model evaluation functionality."""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, 
            test_size=self.config['training']['test_size'],
            random_state=self.config['data']['random_state'],
            stratify=self.y
        )
        
        # Train model
        model = train_model(X_train, y_train, self.config)
        
        # Evaluate model
        y_pred, accuracy = evaluate_model(model, X_test, y_test)
        
        # Test predictions
        self.assertEqual(len(y_pred), len(y_test))
        self.assertTrue(all(pred in [0, 1] for pred in y_pred))
        
        # Test accuracy is reasonable
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
    
    def test_data_shape_consistency(self):
        """Test that data shapes are consistent throughout pipeline."""
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, 
            test_size=self.config['training']['test_size'],
            random_state=self.config['data']['random_state'],
            stratify=self.y
        )
        
        # Train model
        model = train_model(X_train, y_train, self.config)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Test shape consistency
        self.assertEqual(len(y_pred), len(y_test))
        self.assertEqual(X_train.shape[1], X_test.shape[1])
        self.assertEqual(len(y_train), X_train.shape[0])
        self.assertEqual(len(y_test), X_test.shape[0])
    
    def test_model_predictions_type(self):
        """Test that model predictions are of correct type."""
        model = train_model(self.X, self.y, self.config)
        predictions = model.predict(self.X.head(10))
        
        # Test predictions are integers
        self.assertTrue(all(isinstance(pred, (int, np.integer)) for pred in predictions))
        
        # Test predictions are in valid range
        self.assertTrue(all(pred in [0, 1] for pred in predictions))


class TestDataValidation(unittest.TestCase):
    """Test cases for data validation."""
    
    def test_missing_values(self):
        """Test handling of missing values."""
        # Create data with missing values
        X = pd.DataFrame({
            'feature_0': [1, 2, np.nan, 4, 5],
            'feature_1': [1, 2, 3, np.nan, 5],
            'feature_2': [1, 2, 3, 4, 5]
        })
        y = pd.Series([0, 1, 0, 1, 0])
        
        # Check for missing values
        missing_values = X.isnull().sum().sum()
        self.assertGreater(missing_values, 0)
    
    def test_data_types(self):
        """Test data type validation."""
        # Create mixed data types
        X = pd.DataFrame({
            'numeric_feature': [1, 2, 3, 4, 5],
            'string_feature': ['a', 'b', 'c', 'd', 'e']
        })
        
        # Test numeric features only
        numeric_features = X.select_dtypes(include=[np.number]).columns
        self.assertEqual(len(numeric_features), 1)
        self.assertIn('numeric_feature', numeric_features)


if __name__ == '__main__':
    # Run the tests
    unittest.main(verbosity=2)
