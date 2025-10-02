"""
Model Explainability with SHAP

This module provides comprehensive model interpretability and explainability
using SHAP (SHapley Additive exPlanations) for understanding model decisions.
"""

import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings('ignore')


class ModelExplainer:
    """
    Comprehensive model explainability using SHAP.
    
    Features:
    - Global feature importance
    - Local explanations for individual predictions
    - Feature interaction analysis
    - Waterfall plots for decision paths
    - Summary plots and dependency plots
    """
    
    def __init__(self, model, X_train, X_test=None):
        """
        Initialize the model explainer.
        
        Args:
            model: Trained machine learning model
            X_train: Training features
            X_test: Test features (optional)
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        
        # Initialize SHAP explainer based on model type
        self.explainer = self._create_explainer()
        
        # Calculate SHAP values
        self.shap_values = None
        self.expected_value = None
        
    def _create_explainer(self):
        """Create appropriate SHAP explainer for the model."""
        if isinstance(self.model, RandomForestClassifier):
            # TreeExplainer is optimized for tree-based models
            return shap.TreeExplainer(self.model)
        else:
            # KernelExplainer works with any model but is slower
            return shap.KernelExplainer(self.model.predict_proba, self.X_train.sample(100))
    
    def calculate_shap_values(self, X=None):
        """
        Calculate SHAP values for the given data.
        
        Args:
            X: Features to explain (uses X_test if None)
        
        Returns:
            numpy.ndarray: SHAP values
        """
        if X is None:
            X = self.X_test
        
        if X is None:
            raise ValueError("No data provided for SHAP value calculation")
        
        # Calculate SHAP values
        if isinstance(self.explainer, shap.TreeExplainer):
            self.shap_values = self.explainer.shap_values(X)
            self.expected_value = self.explainer.expected_value
        else:
            self.shap_values = self.explainer.shap_values(X)
            self.expected_value = self.explainer.expected_value
        
        return self.shap_values
    
    def plot_summary(self, max_display=15, show=True):
        """
        Create SHAP summary plot showing feature importance.
        
        Args:
            max_display (int): Maximum number of features to display
            show (bool): Whether to display the plot
        
        Returns:
            matplotlib.figure.Figure: Summary plot
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        plt.figure(figsize=(10, 8))
        
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            # For multi-class, use class 1 (positive class)
            shap_values_to_plot = self.shap_values[1]
        else:
            shap_values_to_plot = self.shap_values
        
        shap.summary_plot(
            shap_values_to_plot, 
            self.X_test, 
            max_display=max_display,
            show=False
        )
        
        plt.title('SHAP Summary Plot - Feature Importance', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if show:
            plt.show()
        
        return plt.gcf()
    
    def plot_waterfall(self, instance_idx=0, max_display=10, show=True):
        """
        Create waterfall plot for a specific prediction.
        
        Args:
            instance_idx (int): Index of instance to explain
            max_display (int): Maximum number of features to display
            show (bool): Whether to display the plot
        
        Returns:
            matplotlib.figure.Figure: Waterfall plot
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values_to_plot = self.shap_values[1]
        else:
            shap_values_to_plot = self.shap_values
        
        plt.figure(figsize=(12, 8))
        
        shap.waterfall_plot(
            self.expected_value[1] if isinstance(self.expected_value, list) else self.expected_value,
            shap_values_to_plot[instance_idx],
            self.X_test.iloc[instance_idx],
            max_display=max_display,
            show=False
        )
        
        plt.title(f'SHAP Waterfall Plot - Instance {instance_idx}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if show:
            plt.show()
        
        return plt.gcf()
    
    def plot_dependency(self, feature_name, show=True):
        """
        Create dependency plot for a specific feature.
        
        Args:
            feature_name (str): Name of the feature to analyze
            show (bool): Whether to display the plot
        
        Returns:
            matplotlib.figure.Figure: Dependency plot
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values_to_plot = self.shap_values[1]
        else:
            shap_values_to_plot = self.shap_values
        
        plt.figure(figsize=(10, 6))
        
        shap.dependence_plot(
            feature_name,
            shap_values_to_plot,
            self.X_test,
            show=False
        )
        
        plt.title(f'SHAP Dependence Plot - {feature_name}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if show:
            plt.show()
        
        return plt.gcf()
    
    def plot_force(self, instance_idx=0, show=True):
        """
        Create force plot for a specific prediction.
        
        Args:
            instance_idx (int): Index of instance to explain
            show (bool): Whether to display the plot
        
        Returns:
            matplotlib.figure.Figure: Force plot
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values_to_plot = self.shap_values[1]
            expected_value_to_plot = self.expected_value[1]
        else:
            shap_values_to_plot = self.shap_values
            expected_value_to_plot = self.expected_value
        
        plt.figure(figsize=(12, 6))
        
        shap.force_plot(
            expected_value_to_plot,
            shap_values_to_plot[instance_idx],
            self.X_test.iloc[instance_idx],
            matplotlib=True,
            show=False
        )
        
        plt.title(f'SHAP Force Plot - Instance {instance_idx}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if show:
            plt.show()
        
        return plt.gcf()
    
    def get_feature_importance(self):
        """
        Get feature importance based on mean absolute SHAP values.
        
        Returns:
            pandas.DataFrame: Feature importance dataframe
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values_to_plot = self.shap_values[1]
        else:
            shap_values_to_plot = self.shap_values
        
        # Calculate mean absolute SHAP values
        importance = np.mean(np.abs(shap_values_to_plot), axis=0)
        
        # Create dataframe
        feature_importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance
    
    def create_interactive_dashboard(self, save_html=True):
        """
        Create an interactive SHAP dashboard using Plotly.
        
        Args:
            save_html (bool): Whether to save as HTML file
        
        Returns:
            plotly.graph_objects.Figure: Interactive dashboard
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values_to_plot = self.shap_values[1]
        else:
            shap_values_to_plot = self.shap_values
        
        # Get feature importance
        importance_df = self.get_feature_importance()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Feature Importance', 'SHAP Values Distribution', 
                          'Feature vs SHAP Value', 'Top Features Impact'),
            specs=[[{"type": "bar"}, {"type": "histogram"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # 1. Feature Importance
        fig.add_trace(
            go.Bar(
                x=importance_df.head(10)['importance'],
                y=importance_df.head(10)['feature'],
                orientation='h',
                name='Importance',
                marker_color='lightblue'
            ),
            row=1, col=1
        )
        
        # 2. SHAP Values Distribution
        fig.add_trace(
            go.Histogram(
                x=shap_values_to_plot.flatten(),
                name='SHAP Values',
                marker_color='lightgreen',
                nbinsx=50
            ),
            row=1, col=2
        )
        
        # 3. Feature vs SHAP Value (using first feature as example)
        feature_name = importance_df.iloc[0]['feature']
        feature_idx = list(self.X_train.columns).index(feature_name)
        
        fig.add_trace(
            go.Scatter(
                x=self.X_test.iloc[:, feature_idx],
                y=shap_values_to_plot[:, feature_idx],
                mode='markers',
                name=f'{feature_name} vs SHAP',
                marker=dict(color='red', size=4, opacity=0.6)
            ),
            row=2, col=1
        )
        
        # 4. Top Features Impact
        top_features = importance_df.head(5)
        colors = ['red' if val < 0 else 'blue' for val in top_features['importance']]
        
        fig.add_trace(
            go.Bar(
                x=top_features['feature'],
                y=top_features['importance'],
                name='Top Features',
                marker_color=colors
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="🔍 SHAP Model Explainability Dashboard",
            title_x=0.5,
            height=800,
            showlegend=False
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Importance", row=1, col=1)
        fig.update_yaxes(title_text="Features", row=1, col=1)
        
        fig.update_xaxes(title_text="SHAP Value", row=1, col=2)
        fig.update_yaxes(title_text="Count", row=1, col=2)
        
        fig.update_xaxes(title_text=feature_name, row=2, col=1)
        fig.update_yaxes(title_text="SHAP Value", row=2, col=1)
        
        fig.update_xaxes(title_text="Features", row=2, col=2)
        fig.update_yaxes(title_text="Importance", row=2, col=2)
        
        if save_html:
            fig.write_html("shap_dashboard.html")
            print("✅ Interactive SHAP dashboard saved as 'shap_dashboard.html'")
        
        return fig
    
    def explain_prediction(self, instance_idx=0, max_features=10):
        """
        Explain a specific prediction in detail.
        
        Args:
            instance_idx (int): Index of instance to explain
            max_features (int): Maximum number of features to show
        
        Returns:
            dict: Detailed explanation
        """
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle multi-class case
        if isinstance(self.shap_values, list):
            shap_values_to_plot = self.shap_values[1]
            expected_value_to_plot = self.expected_value[1]
        else:
            shap_values_to_plot = self.shap_values
            expected_value_to_plot = self.expected_value
        
        # Get prediction
        prediction = self.model.predict(self.X_test.iloc[[instance_idx]])[0]
        prediction_proba = self.model.predict_proba(self.X_test.iloc[[instance_idx]])[0]
        
        # Get feature contributions
        feature_contributions = []
        for i, feature in enumerate(self.X_train.columns):
            feature_contributions.append({
                'feature': feature,
                'value': self.X_test.iloc[instance_idx, i],
                'shap_value': shap_values_to_plot[instance_idx, i],
                'contribution': shap_values_to_plot[instance_idx, i]
            })
        
        # Sort by absolute contribution
        feature_contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
        
        explanation = {
            'instance_idx': instance_idx,
            'prediction': prediction,
            'prediction_probability': prediction_proba,
            'expected_value': expected_value_to_plot,
            'top_features': feature_contributions[:max_features],
            'total_contribution': sum(f['contribution'] for f in feature_contributions)
        }
        
        return explanation


def main():
    """
    Example usage of model explainability.
    """
    print("🔍 Model Explainability Demo")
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
    
    # Convert to DataFrame
    feature_names = [f'feature_{i}' for i in range(20)]
    X = pd.DataFrame(X, columns=feature_names)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Initialize explainer
    print("Initializing SHAP explainer...")
    explainer = ModelExplainer(model, X_train, X_test)
    
    # Calculate SHAP values
    print("Calculating SHAP values...")
    explainer.calculate_shap_values()
    
    # Create visualizations
    print("Creating explainability plots...")
    
    # Summary plot
    explainer.plot_summary()
    plt.savefig('plots/shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Waterfall plot
    explainer.plot_waterfall(instance_idx=0)
    plt.savefig('plots/shap_waterfall.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Dependency plot
    top_feature = explainer.get_feature_importance().iloc[0]['feature']
    explainer.plot_dependency(top_feature)
    plt.savefig('plots/shap_dependency.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Interactive dashboard
    print("Creating interactive dashboard...")
    explainer.create_interactive_dashboard()
    
    # Explain specific prediction
    print("\n📋 Explaining first prediction:")
    explanation = explainer.explain_prediction(instance_idx=0)
    
    print(f"Prediction: {explanation['prediction']}")
    print(f"Probability: {explanation['prediction_probability']}")
    print("\nTop contributing features:")
    
    for feature in explanation['top_features'][:5]:
        print(f"  {feature['feature']}: {feature['value']:.3f} (SHAP: {feature['shap_value']:.3f})")
    
    print("\n✅ Model explainability analysis completed!")
    print("📊 Check the generated plots and 'shap_dashboard.html' for interactive analysis.")


if __name__ == "__main__":
    main()
