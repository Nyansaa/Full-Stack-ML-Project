"""
🚀 Interactive Machine Learning Dashboard
A beautiful Streamlit app for model training, evaluation, and prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import yaml
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import seaborn as sns
import matplotlib.pyplot as plt
from io import BytesIO
import base64

# Page configuration
st.set_page_config(
    page_title="🤖 ML Project Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def create_sample_data(n_samples=1000, n_features=20):
    """Create sample data for demonstration."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_redundant=0,
        n_informative=n_features,
        n_clusters_per_class=1,
        random_state=42
    )
    
    feature_names = [f'Feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df['Target'] = y
    
    return df

def train_multiple_models(X_train, y_train):
    """Train multiple models for comparison."""
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(probability=True, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42)
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
    
    return trained_models

def evaluate_models(models, X_test, y_test):
    """Evaluate multiple models and return results."""
    results = {}
    
    for name, model in models.items():
        # Predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_test, y_test, cv=5)
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        results[name] = {
            'predictions': y_pred,
            'probabilities': y_proba,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'roc_auc': roc_auc,
            'fpr': fpr,
            'tpr': tpr
        }
    
    return results

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 Machine Learning Project Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    # Data parameters
    st.sidebar.subheader("📊 Data Parameters")
    n_samples = st.sidebar.slider("Number of Samples", 500, 2000, 1000)
    n_features = st.sidebar.slider("Number of Features", 10, 50, 20)
    
    # Model selection
    st.sidebar.subheader("🤖 Model Selection")
    selected_models = st.sidebar.multiselect(
        "Choose Models to Compare",
        ['Random Forest', 'Gradient Boosting', 'Support Vector Machine', 'Logistic Regression'],
        default=['Random Forest', 'Gradient Boosting']
    )
    
    # Main content
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Data Overview", "🤖 Model Training", "📈 Model Comparison", "🔍 Model Analysis", "🎯 Predictions"])
    
    with tab1:
        st.header("📊 Data Overview")
        
        # Generate data
        with st.spinner("Generating data..."):
            data = create_sample_data(n_samples, n_features)
        
        # Data info
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", f"{data.shape[0]:,}")
        with col2:
            st.metric("Features", data.shape[1] - 1)
        with col3:
            st.metric("Target Classes", len(data['Target'].unique()))
        with col4:
            class_balance = data['Target'].value_counts(normalize=True)[0] * 100
            st.metric("Class Balance", f"{class_balance:.1f}%")
        
        # Data preview
        st.subheader("📋 Data Preview")
        st.dataframe(data.head(10), use_container_width=True)
        
        # Target distribution
        st.subheader("🎯 Target Distribution")
        target_counts = data['Target'].value_counts()
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_bar = px.bar(
                x=target_counts.index,
                y=target_counts.values,
                title="Target Distribution (Bar Chart)",
                labels={'x': 'Target Class', 'y': 'Count'}
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col2:
            fig_pie = px.pie(
                values=target_counts.values,
                names=target_counts.index,
                title="Target Distribution (Pie Chart)"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        # Feature correlation
        st.subheader("🔗 Feature Correlation Heatmap")
        corr_matrix = data.drop('Target', axis=1).corr()
        
        fig_heatmap = px.imshow(
            corr_matrix,
            title="Feature Correlation Matrix",
            color_continuous_scale='RdBu_r'
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab2:
        st.header("🤖 Model Training")
        
        if st.button("🚀 Train Models", type="primary"):
            # Prepare data
            X = data.drop('Target', axis=1)
            y = data['Target']
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Train models
            with st.spinner("Training models..."):
                models = train_multiple_models(X_train, y_train)
                
                # Filter selected models
                selected_model_objects = {name: models[name] for name in selected_models if name in models}
                
                # Evaluate models
                results = evaluate_models(selected_model_objects, X_test, y_test)
            
            # Store in session state
            st.session_state.models = selected_model_objects
            st.session_state.results = results
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            
            st.success("✅ Models trained successfully!")
    
    with tab3:
        st.header("📈 Model Comparison")
        
        if 'results' in st.session_state:
            results = st.session_state.results
            
            # Performance metrics
            st.subheader("📊 Performance Metrics")
            
            metrics_df = pd.DataFrame({
                'Model': list(results.keys()),
                'CV Score (Mean)': [results[model]['cv_mean'] for model in results.keys()],
                'CV Score (Std)': [results[model]['cv_std'] for model in results.keys()],
                'ROC AUC': [results[model]['roc_auc'] for model in results.keys()]
            })
            
            # Sort by CV Score
            metrics_df = metrics_df.sort_values('CV Score (Mean)', ascending=False)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.dataframe(metrics_df, use_container_width=True)
            
            with col2:
                # Performance comparison chart
                fig_perf = px.bar(
                    metrics_df,
                    x='Model',
                    y='CV Score (Mean)',
                    error_y='CV Score (Std)',
                    title="Model Performance Comparison",
                    color='CV Score (Mean)',
                    color_continuous_scale='Viridis'
                )
                fig_perf.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig_perf, use_container_width=True)
            
            # ROC Curves
            st.subheader("📈 ROC Curves")
            
            fig_roc = go.Figure()
            
            for name, result in results.items():
                fig_roc.add_trace(go.Scatter(
                    x=result['fpr'],
                    y=result['tpr'],
                    mode='lines',
                    name=f"{name} (AUC = {result['roc_auc']:.3f})",
                    line=dict(width=3)
                ))
            
            # Add diagonal line
            fig_roc.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Random Classifier',
                line=dict(dash='dash', color='gray')
            ))
            
            fig_roc.update_layout(
                title="ROC Curves Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                width=800,
                height=500
            )
            
            st.plotly_chart(fig_roc, use_container_width=True)
        
        else:
            st.info("👆 Please train models first using the 'Model Training' tab.")
    
    with tab4:
        st.header("🔍 Model Analysis")
        
        if 'models' in st.session_state and 'results' in st.session_state:
            # Best model selection
            results = st.session_state.results
            best_model_name = max(results.keys(), key=lambda x: results[x]['cv_mean'])
            
            st.subheader(f"🏆 Best Model: {best_model_name}")
            
            best_model = st.session_state.models[best_model_name]
            y_test = st.session_state.y_test
            y_pred = results[best_model_name]['predictions']
            
            # Confusion Matrix
            st.subheader("📊 Confusion Matrix")
            
            cm = confusion_matrix(y_test, y_pred)
            
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                aspect="auto",
                title="Confusion Matrix",
                labels=dict(x="Predicted", y="Actual"),
                color_continuous_scale='Blues'
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Classification Report
            st.subheader("📋 Classification Report")
            
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            
            st.dataframe(report_df, use_container_width=True)
            
            # Feature Importance (if available)
            if hasattr(best_model, 'feature_importances_'):
                st.subheader("🎯 Feature Importance")
                
                feature_importance = pd.DataFrame({
                    'Feature': st.session_state.X_test.columns,
                    'Importance': best_model.feature_importances_
                }).sort_values('Importance', ascending=True)
                
                fig_imp = px.bar(
                    feature_importance.tail(15),
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title="Top 15 Most Important Features",
                    color='Importance',
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig_imp, use_container_width=True)
        
        else:
            st.info("👆 Please train models first using the 'Model Training' tab.")
    
    with tab5:
        st.header("🎯 Make Predictions")
        
        if 'models' in st.session_state:
            results = st.session_state.results
            best_model_name = max(results.keys(), key=lambda x: results[x]['cv_mean'])
            best_model = st.session_state.models[best_model_name]
            
            st.subheader(f"Using Best Model: {best_model_name}")
            
            # Input form
            st.subheader("📝 Input Features")
            
            # Create input fields for features
            feature_inputs = {}
            cols = st.columns(3)
            
            for i, feature in enumerate(st.session_state.X_test.columns):
                col_idx = i % 3
                with cols[col_idx]:
                    feature_inputs[feature] = st.number_input(
                        feature,
                        value=float(st.session_state.X_test[feature].mean()),
                        step=0.1
                    )
            
            # Make prediction
            if st.button("🔮 Make Prediction", type="primary"):
                # Create input array
                input_data = np.array([list(feature_inputs.values())]).reshape(1, -1)
                
                # Make prediction
                prediction = best_model.predict(input_data)[0]
                probability = best_model.predict_proba(input_data)[0]
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Prediction", f"Class {prediction}")
                
                with col2:
                    st.metric("Confidence (Class 0)", f"{probability[0]:.3f}")
                
                with col3:
                    st.metric("Confidence (Class 1)", f"{probability[1]:.3f}")
                
                # Probability visualization
                fig_prob = px.bar(
                    x=['Class 0', 'Class 1'],
                    y=probability,
                    title="Prediction Probabilities",
                    color=probability,
                    color_continuous_scale='RdYlBu_r'
                )
                st.plotly_chart(fig_prob, use_container_width=True)
        
        else:
            st.info("👆 Please train models first using the 'Model Training' tab.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            🚀 Built with Streamlit | 🤖 Machine Learning Dashboard | 📊 Interactive Analytics
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
