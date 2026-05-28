import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Existing EDA Plots
def plot_age_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['age'], kde=True, ax=ax, color='skyblue')
    ax.set_title('Age Distribution')
    plt.tight_layout()
    return fig

def plot_bmi_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['bmi'], kde=True, ax=ax, color='olive')
    ax.set_title('BMI Distribution')
    plt.tight_layout()
    return fig

def plot_smoker_count(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x='smoker', data=df, ax=ax, palette='Set2')
    ax.set_title('Smoker Count')
    plt.tight_layout()
    return fig

def plot_region_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(x='region', data=df, ax=ax, palette='Pastel1')
    ax.set_title('Region Distribution')
    plt.tight_layout()
    return fig

def plot_charges_vs_smoker(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(x='smoker', y='charges', data=df, ax=ax, palette='Set3')
    ax.set_title('Insurance Charges vs Smoker Status')
    plt.tight_layout()
    return fig

def plot_heatmap(df):
    fig, ax = plt.subplots(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    ax.set_title('Correlation Heatmap')
    plt.tight_layout()
    return fig

# Regression validation visualization
def plot_predictions_vs_actual(y_test, y_pred):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, y_pred, alpha=0.5, color='purple')
    # Draw reference line representing optimal performance mapping
    ideal_line = [y_test.min(), y_test.max()]
    ax.plot(ideal_line, ideal_line, 'r--', lw=2)
    ax.set_xlabel('Actual Charges')
    ax.set_ylabel('Predicted Charges')
    ax.set_title('Actual vs. Predicted Insurance Charges')
    plt.tight_layout()
    return fig

# AdaBoost Regressor Feature Importance mapping
def plot_feature_importance(model, feature_names):
    classifier = model.named_steps['classifier']
    importances = classifier.feature_importances_
    
    feat_importances = pd.Series(importances, index=feature_names)
    feat_importances = feat_importances.sort_values(ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    feat_importances.plot(kind='barh', ax=ax, color='crimson')
    ax.set_title('AdaBoost Regressor Feature Importances')
    ax.set_xlabel('Relative Importance')
    plt.tight_layout()
    return fig