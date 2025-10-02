"""
Model Prediction Script

This script loads a trained model and makes predictions on new data.
"""

import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification


def load_model(model_path='models/trained_model.joblib'):
    """Load the trained model."""
    try:
        model = joblib.load(model_path)
        print(f"Model loaded from: {model_path}")
        return model
    except FileNotFoundError:
        print(f"Model file not found: {model_path}")
        print("Please train the model first by running train_model.py")
        return None


def create_sample_prediction_data(n_samples=100, n_features=20):
    """Create sample data for prediction (same format as training data)."""
    X, _ = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_redundant=0,
        n_informative=n_features,
        n_clusters_per_class=1,
        random_state=123  # Different random state for different data
    )
    
    # Create DataFrame with feature names (must match training data)
    feature_names = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    
    return df


def make_predictions(model, X):
    """Make predictions using the trained model."""
    if model is None:
        return None
    
    # Make predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    
    return predictions, probabilities


def main():
    """Main prediction pipeline."""
    print("=" * 50)
    print("Model Prediction Pipeline")
    print("=" * 50)
    
    # Load model
    model = load_model()
    if model is None:
        return
    
    # Load or create prediction data
    print("Loading prediction data...")
    # In a real scenario, you would load your actual data here
    # prediction_data = pd.read_csv('data/new_data.csv')
    prediction_data = create_sample_prediction_data()
    
    print(f"Prediction data shape: {prediction_data.shape}")
    
    # Make predictions
    predictions, probabilities = make_predictions(model, prediction_data)
    
    if predictions is not None:
        # Display results
        print("\nPrediction Results:")
        print("-" * 30)
        
        # Create results DataFrame
        results_df = prediction_data.copy()
        results_df['prediction'] = predictions
        results_df['probability_class_0'] = probabilities[:, 0]
        results_df['probability_class_1'] = probabilities[:, 1]
        
        # Display first few predictions
        print("First 10 predictions:")
        print(results_df[['prediction', 'probability_class_0', 'probability_class_1']].head(10))
        
        # Summary statistics
        print(f"\nPrediction Summary:")
        print(f"Total predictions: {len(predictions)}")
        print(f"Class 0 predictions: {np.sum(predictions == 0)}")
        print(f"Class 1 predictions: {np.sum(predictions == 1)}")
        
        # Save results
        results_df.to_csv('predictions.csv', index=False)
        print(f"\nResults saved to: predictions.csv")
    
    print("\n" + "=" * 50)
    print("Prediction completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
