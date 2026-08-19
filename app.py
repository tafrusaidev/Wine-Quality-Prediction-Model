import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and Description
st.title("🍷 Wine Quality Prediction App")
st.markdown("---")
st.write("Predict wine quality based on physicochemical properties using Machine Learning")

# Load and Cache Data
@st.cache_data
def load_data():
    df = pd.read_csv('WineQT.csv')
    return df

# Load and Cache Model
@st.cache_resource
def train_model(df):
    X = df.drop(['quality', 'Id'], axis=1)
    y = df['quality']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, X, accuracy, X_test, y_test, y_pred

# Load Data
df = load_data()
model, X, accuracy, X_test, y_test, y_pred = train_model(df)

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Choose a page:", 
                        ["🏠 Home", "🔮 Predict", "📊 Visualizations", "📈 Model Info"])

# ============= HOME PAGE =============
if page == "🏠 Home":
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Overview")
        st.write(f"📊 **Total Samples:** {df.shape[0]}")
        st.write(f"📊 **Total Features:** {df.shape[1]}")
        st.write(f"✅ **Model Accuracy:** {accuracy*100:.2f}%")
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Wine Quality Distribution")
        quality_counts = df['quality'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=quality_counts.index, y=quality_counts.values, palette='viridis', ax=ax)
        ax.set_xlabel('Quality')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Wine Quality')
        st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("Features Used for Prediction")
    st.write(X.columns.tolist())

# ============= PREDICTION PAGE =============
elif page == "🔮 Predict":
    st.subheader("Enter Wine Properties for Quality Prediction")
    
    # Get feature ranges from dataset
    features = X.columns.tolist()
    
    # Create input columns
    col1, col2, col3, col4 = st.columns(4)
    
    user_input = {}
    
    # Create input fields
    inputs = [
        ('fixed acidity', col1),
        ('volatile acidity', col2),
        ('citric acid', col3),
        ('residual sugar', col4),
        ('chlorides', col1),
        ('free sulfur dioxide', col2),
        ('total sulfur dioxide', col3),
        ('density', col4),
        ('pH', col1),
        ('sulphates', col2),
        ('alcohol', col3),
    ]
    
    for feature, col in inputs:
        if feature in X.columns:
            min_val = X[feature].min()
            max_val = X[feature].max()
            avg_val = X[feature].mean()
            
            user_input[feature] = col.slider(
                f"{feature.capitalize()}",
                min_value=float(min_val),
                max_value=float(max_val),
                value=float(avg_val),
                step=0.01
            )
    
    # Prediction Button
    if st.button("🎯 Predict Wine Quality", key="predict_btn"):
        # Prepare input data
        input_df = pd.DataFrame([user_input])
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        prediction_proba = model.predict_proba(input_df)[0]
        
        # Display Results
        st.markdown("---")
        st.subheader("Prediction Result")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 0:
                st.error(f"🍷 Predicted Quality: **Bad Wine (0)**")
                st.write("This wine is predicted to have low quality.")
            else:
                st.success(f"🍷 Predicted Quality: **Good Wine (1)**")
                st.write("This wine is predicted to have good quality!")
        
        with col2:
            st.write("**Confidence Scores:**")
            st.write(f"Bad Wine: {prediction_proba[0]*100:.2f}%")
            st.write(f"Good Wine: {prediction_proba[1]*100:.2f}%")
            
            # Gauge Chart
            fig, ax = plt.subplots(figsize=(6, 4))
            categories = ['Bad', 'Good']
            values = prediction_proba * 100
            colors = ['#ff6b6b', '#51cf66']
            ax.bar(categories, values, color=colors)
            ax.set_ylabel('Confidence (%)')
            ax.set_title('Prediction Confidence')
            ax.set_ylim([0, 100])
            for i, v in enumerate(values):
                ax.text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')
            st.pyplot(fig)

# ============= VISUALIZATIONS PAGE =============
elif page == "📊 Visualizations":
    st.subheader("Data Visualizations")
    
    # Tabs for different visualizations
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Correlation", "Distribution", "Alcohol vs Quality", "Feature Importance", "Confusion Matrix"])
    
    with tab1:
        st.write("**Correlation Heatmap**")
        fig, ax = plt.subplots(figsize=(14, 10))
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax, fmt='.2f')
        st.pyplot(fig)
    
    with tab2:
        st.write("**Wine Quality Distribution**")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(df['quality'], kde=True, bins=10, ax=ax)
        ax.set_xlabel('Quality')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Wine Quality')
        st.pyplot(fig)
    
    with tab3:
        st.write("**Alcohol Content vs Wine Quality**")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x='quality', y='alcohol', data=df, palette='Set2', ax=ax)
        ax.set_xlabel('Quality')
        ax.set_ylabel('Alcohol %')
        ax.set_title('Average Alcohol Content by Wine Quality')
        st.pyplot(fig)
    
    with tab4:
        st.write("**Feature Importance**")
        feature_importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 6))
        feature_importance.plot(kind='bar', ax=ax, color='skyblue')
        ax.set_xlabel('Features')
        ax.set_ylabel('Importance')
        ax.set_title('Feature Importance in Model')
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)
    
    with tab5:
        st.write("**Confusion Matrix**")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                   xticklabels=['Bad', 'Good'], yticklabels=['Bad', 'Good'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)

# ============= MODEL INFO PAGE =============
elif page == "📈 Model Info":
    st.subheader("Model Performance & Details")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Accuracy", f"{accuracy*100:.2f}%")
    
    with col2:
        st.metric("Total Samples", df.shape[0])
    
    with col3:
        st.metric("Number of Features", df.shape[1] - 2)  # Exclude quality and Id
    
    with col4:
        st.metric("Test Set Size", len(y_test))
    
    st.markdown("---")
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=['Bad Wine', 'Good Wine'], output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Model Parameters")
    st.write("""
    - **Algorithm:** Random Forest Classifier
    - **Number of Trees:** 100
    - **Test Size:** 20% of data
    - **Random State:** 42
    """)
    
    st.markdown("---")
    st.subheader("Feature Statistics")
    st.dataframe(df.describe(), use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center'>"
    "<p>🍷 Wine Quality Prediction App | Built with Streamlit & Scikit-Learn</p>"
    "</div>",
    unsafe_allow_html=True
)
