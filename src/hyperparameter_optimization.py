"""
 Hyperparameter Optimization with Optuna

This module provides advanced hyperparameter optimization capabilities
using Optuna for automated model tuning and performance enhancement.
"""

import optuna
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.datasets import make_classification
import joblib
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns


class HyperparameterOptimizer:
    """
    Advanced hyperparameter optimization using Optuna.
    
    Features:
    - Multiple optimization objectives
    - Early stopping
    - Pruning for efficiency
    - Visualization of optimization process
    - Export of best parameters
    """
    
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.study = None
        self.best_model = None
        self.optimization_history = []
    
    def optimize_random_forest(self, n_trials=50, timeout=300):
        """
        Optimize Random Forest hyperparameters.
        
        Args:
            n_trials (int): Number of optimization trials
            timeout (int): Timeout in seconds
        
        Returns:
            dict: Best parameters and performance metrics
        """
        
        def objective(trial):
            # Define hyperparameter space
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                'random_state': 42
            }
            
            # Create and train model
            model = RandomForestClassifier(**params)
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train, self.y_train, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='accuracy'
            )
            
            return cv_scores.mean()
        
        # Create study
        self.study = optuna.create_study(
            direction='maximize',
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )
        
        # Optimize
        self.study.optimize(objective, n_trials=n_trials, timeout=timeout)
        
        # Get best model
        best_params = self.study.best_params
        best_params['random_state'] = 42
        
        self.best_model = RandomForestClassifier(**best_params)
        self.best_model.fit(self.X_train, self.y_train)
        
        # Evaluate on test set
        y_pred = self.best_model.predict(self.X_test)
        
        results = {
            'best_params': best_params,
            'best_cv_score': self.study.best_value,
            'test_accuracy': accuracy_score(self.y_test, y_pred),
            'test_precision': precision_score(self.y_test, y_pred),
            'test_recall': recall_score(self.y_test, y_pred),
            'test_f1': f1_score(self.y_test, y_pred),
            'n_trials': len(self.study.trials)
        }
        
        return results
    
    def optimize_gradient_boosting(self, n_trials=50, timeout=300):
        """
        Optimize Gradient Boosting hyperparameters.
        
        Args:
            n_trials (int): Number of optimization trials
            timeout (int): Timeout in seconds
        
        Returns:
            dict: Best parameters and performance metrics
        """
        
        def objective(trial):
            # Define hyperparameter space
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'random_state': 42
            }
            
            # Create and train model
            model = GradientBoostingClassifier(**params)
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train, self.y_train, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='accuracy'
            )
            
            return cv_scores.mean()
        
        # Create study
        self.study = optuna.create_study(
            direction='maximize',
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )
        
        # Optimize
        self.study.optimize(objective, n_trials=n_trials, timeout=timeout)
        
        # Get best model
        best_params = self.study.best_params
        best_params['random_state'] = 42
        
        self.best_model = GradientBoostingClassifier(**best_params)
        self.best_model.fit(self.X_train, self.y_train)
        
        # Evaluate on test set
        y_pred = self.best_model.predict(self.X_test)
        
        results = {
            'best_params': best_params,
            'best_cv_score': self.study.best_value,
            'test_accuracy': accuracy_score(self.y_test, y_pred),
            'test_precision': precision_score(self.y_test, y_pred),
            'test_recall': recall_score(self.y_test, y_pred),
            'test_f1': f1_score(self.y_test, y_pred),
            'n_trials': len(self.study.trials)
        }
        
        return results
    
    def optimize_svm(self, n_trials=30, timeout=300):
        """
        Optimize Support Vector Machine hyperparameters.
        
        Args:
            n_trials (int): Number of optimization trials
            timeout (int): Timeout in seconds
        
        Returns:
            dict: Best parameters and performance metrics
        """
        
        def objective(trial):
            # Define hyperparameter space
            params = {
                'C': trial.suggest_float('C', 0.1, 100, log=True),
                'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
                'kernel': trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid']),
                'probability': True,
                'random_state': 42
            }
            
            # Create and train model
            model = SVC(**params)
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train, self.y_train, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring='accuracy'
            )
            
            return cv_scores.mean()
        
        # Create study
        self.study = optuna.create_study(
            direction='maximize',
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=5)
        )
        
        # Optimize
        self.study.optimize(objective, n_trials=n_trials, timeout=timeout)
        
        # Get best model
        best_params = self.study.best_params
        best_params['probability'] = True
        best_params['random_state'] = 42
        
        self.best_model = SVC(**best_params)
        self.best_model.fit(self.X_train, self.y_train)
        
        # Evaluate on test set
        y_pred = self.best_model.predict(self.X_test)
        
        results = {
            'best_params': best_params,
            'best_cv_score': self.study.best_value,
            'test_accuracy': accuracy_score(self.y_test, y_pred),
            'test_precision': precision_score(self.y_test, y_pred),
            'test_recall': recall_score(self.y_test, y_pred),
            'test_f1': f1_score(self.y_test, y_pred),
            'n_trials': len(self.study.trials)
        }
        
        return results
    
    def plot_optimization_history(self):
        """
        Plot optimization history showing convergence.
        
        Returns:
            matplotlib.figure.Figure: Optimization history plot
        """
        if self.study is None:
            raise ValueError("No optimization study found. Run optimization first.")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: Optimization history
        trials = self.study.trials
        values = [t.value for t in trials if t.value is not None]
        best_values = [max(values[:i+1]) for i in range(len(values))]
        
        ax1.plot(range(1, len(values) + 1), values, 'o-', alpha=0.7, label='Trial Values')
        ax1.plot(range(1, len(best_values) + 1), best_values, 'r-', linewidth=2, label='Best Value')
        ax1.set_xlabel('Trial Number')
        ax1.set_ylabel('CV Score')
        ax1.set_title('Optimization History')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Parameter importance
        importance = optuna.importance.get_param_importances(self.study)
        
        if importance:
            params = list(importance.keys())
            values = list(importance.values())
            
            ax2.barh(params, values)
            ax2.set_xlabel('Importance')
            ax2.set_title('Parameter Importance')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def save_results(self, filename_prefix="optimization_results"):
        """
        Save optimization results to files.
        
        Args:
            filename_prefix (str): Prefix for saved files
        """
        if self.study is None:
            raise ValueError("No optimization study found. Run optimization first.")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save best parameters as JSON
        best_params_file = f"{filename_prefix}_best_params_{timestamp}.json"
        with open(best_params_file, 'w') as f:
            json.dump({
                'best_params': self.study.best_params,
                'best_value': self.study.best_value,
                'n_trials': len(self.study.trials),
                'optimization_date': timestamp
            }, f, indent=2)
        
        # Save optimized model
        model_file = f"{filename_prefix}_model_{timestamp}.joblib"
        if self.best_model is not None:
            joblib.dump(self.best_model, model_file)
        
        # Save optimization history plot
        plot_file = f"{filename_prefix}_history_{timestamp}.png"
        fig = self.plot_optimization_history()
        fig.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        print(f"✅ Results saved:")
        print(f"   - Best parameters: {best_params_file}")
        print(f"   - Optimized model: {model_file}")
        print(f"   - History plot: {plot_file}")


def main():
    """
    Example usage of hyperparameter optimization.
    """
    print("🎯 Hyperparameter Optimization Demo")
    print("=" * 50)
    
    # Create sample data
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_redundant=0,
        n_informative=20,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Initialize optimizer
    optimizer = HyperparameterOptimizer(X_train, y_train, X_test, y_test)
    
    # Optimize Random Forest
    print("\n🌲 Optimizing Random Forest...")
    rf_results = optimizer.optimize_random_forest(n_trials=20)
    
    print(f"Best CV Score: {rf_results['best_cv_score']:.4f}")
    print(f"Test Accuracy: {rf_results['test_accuracy']:.4f}")
    print(f"Best Parameters: {rf_results['best_params']}")
    
    # Save results
    optimizer.save_results("random_forest_opt")
    
    print("\n✅ Hyperparameter optimization completed!")


if __name__ == "__main__":
    main()
