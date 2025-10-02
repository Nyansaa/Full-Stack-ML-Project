"""
Machine Learning Model Training Script

This script demonstrates a complete ML pipeline including:
- Data loading and preprocessing
- Model training and evaluation
- Model persistence
- Results visualization
"""

import os
import yaml
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.datasets import make_classification

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def create_sample_data(n_samples=1000, n_features=20, n_classes=2):
    """Create sample classification data for demonstration."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_redundant=0,
        n_informative=n_features,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Create DataFrame with feature names
    feature_names = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df


def load_data(config):
    """Load and prepare data for training."""
    print("Loading data...")
    
    # For demonstration, create sample data
    # In a real project, you would load from the specified files
    data = create_sample_data()
    
    # Split features and target
    X = data.drop('target', axis=1)
    y = data['target']
    
    print(f"Data shape: {data.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    return X, y


def train_model(X_train, y_train, config):
    """Train the machine learning model."""
    print("Training model...")
    
    # Initialize model based on config
    model_name = config['model']['name']
    model_params = config['model']['params']
    
    if model_name == "RandomForestClassifier":
        model = RandomForestClassifier(**model_params)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
    # Train the model
    model.fit(X_train, y_train)
    
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model."""
    print("Evaluating model...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    # Generate classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_test, y_test, cv=5)
    print(f"\nCross-validation scores: {cv_scores}")
    print(f"CV Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return y_pred, accuracy


def plot_results(y_test, y_pred, model, X_test):
    """Create visualization plots for the results."""
    print("Creating plots...")
    
    # Create plots directory if it doesn't exist
    os.makedirs('plots', exist_ok=True)
    
    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Feature Importance (if available)
    if hasattr(model, 'feature_importances_'):
        plt.figure(figsize=(10, 6))
        feature_importance = pd.DataFrame({
            'feature': X_test.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
        plt.title('Top 10 Feature Importances')
        plt.xlabel('Importance')
        plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("Plots saved to 'plots/' directory")


def save_model(model, config):
    """Save the trained model."""
    print("Saving model...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save model
    model_path = config['output']['model_path']
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")


def main():
    """Main training pipeline."""
    print("=" * 50)
    print("Machine Learning Training Pipeline")
    print("=" * 50)
    
    # Load configuration
    config = load_config()
    
    # Load and prepare data
    X, y = load_data(config)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config['training']['test_size'],
        random_state=config['data']['random_state'],
        stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Train model
    model = train_model(X_train, y_train, config)
    
    # Evaluate model
    y_pred, accuracy = evaluate_model(model, X_test, y_test)
    
    # Create visualizations
    plot_results(y_test, y_pred, model, X_test)
    
    # Save model
    save_model(model, config)
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
