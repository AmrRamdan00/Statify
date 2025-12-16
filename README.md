# Statify - Data Analysis & Machine Learning

A comprehensive, modern data analysis application built with CustomTkinter. Load CSV/Excel data, visualize it with multiple chart types, analyze data quality, and train machine learning models automatically.

## Features

### Data Management
- **Import**: Load CSV and Excel files
- **Online Import**: 
  - SQL Databases (PostgreSQL, MySQL, SQL Server, SQLite)
  - Kaggle datasets and online CSV/Excel files
  - Custom database connections
- **View**: Inspect up to 5000 rows with zoom functionality (Ctrl+Scroll)
- **Quality Analysis**: Detect missing values, duplicates, outliers, and data type issues
- **Data Cleaning**: Remove duplicates, missing values, and outliers
- **Feature Engineering**: One-hot encoding for categorical variables

### Visualizations
- Bar Charts, Line Charts, Pie Charts
- Histograms, Box Plots, Scatter Plots
- Customizable colors, labels, and grid
- Chart-specific options (bins, aggregation, orientation)
- Export plots as PNG

### Statistics
- Descriptive statistics (count, mean, median, std, min, max)
- Per-column numeric analysis
- Export statistics as CSV

### **NEW: Machine Learning** 🚀
- **Auto-Detection**: Automatically selects the best model for your data
- **Supervised Learning**:
  - Linear Regression (continuous targets)
  - Logistic Regression (binary classification)
  - Random Forest Classification (multi-class)
- **Unsupervised Learning**:
  - K-Means Clustering (automatic optimal cluster detection)
- **Automatic Data Preprocessing**:
  - Handles categorical features (label encoding)
  - Feature scaling (StandardScaler)
  - Train-test split
- **Results**:
  - Comprehensive metrics (R², RMSE, accuracy, precision, recall, F1-score)
  - Visual charts (predictions vs actual, confusion matrix, feature importance, clusters)
  - Detailed interpretation guide

## Setup

1. Install Python 3.10+
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run

```powershell
python Main.py
```

## How to Use

### Load Data
- **Local Files**: File → Open CSV/Excel or use toolbar buttons
- **SQL Database**: File → Import from SQL Database
  - Supports PostgreSQL, MySQL, SQL Server, SQLite
  - Enter connection details and SQL query
  - Auto-connects and imports results
- **Online Sources**: File → Import from Kaggle URL
  - Direct CSV/Excel URLs
  - Public datasets from any source
- Data appears in the Data tab

### Analyze Data Quality
1. Go to Quality tab
2. Click "Analyze data quality" to see issues
3. Click "Apply cleaning" to fix issues automatically

### Create Visualizations
1. Select plot type from sidebar
2. Choose X and Y columns
3. Customize colors, labels, and options
4. Click "Update Chart" or "Show Chart"

### **Train ML Models** 🎯
1. Go to "ML Models" tab
2. Select target column (what you want to predict)
3. Choose model type or leave as "Auto-detect"
4. Adjust test size (10-40%)
5. Click "🚀 Train Model"
6. View results and visualization

#### ML Model Selection Guide
- **Auto-detect**: App automatically chooses best model
- **Linear Regression**: Predicting continuous numbers (price, temperature, etc.)
- **Logistic Regression**: Binary yes/no predictions
- **Classification**: Multiple categories
- **Clustering**: Find natural groups in data (no target needed)

### Export
- **Export Stats CSV**: Save statistics table
- **Export Plot PNG**: Save current visualization
- **Export Report**: Comprehensive text report with plot

## Zoom Feature
Hold **Ctrl** and scroll mouse wheel on the data table to zoom in/out

## ML Examples

### Regression Example
- **Data**: House prices with features (size, bedrooms, location)
- **Target**: Price
- **Model**: Auto-detect → Linear Regression
- **Results**: R² score, RMSE, scatter plot of predictions vs actual

### Classification Example
- **Data**: Customer data with purchase history
- **Target**: Will they buy? (Yes/No)
- **Model**: Auto-detect → Logistic Regression
- **Results**: Accuracy, confusion matrix, precision/recall

### Clustering Example
- **Data**: Customer behavior data
- **No Target Needed**
- **Model**: Clustering
- **Results**: Optimal number of clusters, silhouette score, cluster visualization

## Technical Details
- **UI**: CustomTkinter (modern, dark/light themes)
- **Data**: pandas, numpy
- **Visualization**: matplotlib
- **Database**: SQLAlchemy, psycopg2, pymysql, sqlite3
  - Full SQL support for major databases
  - Connection pooling and query optimization
- **ML**: scikit-learn
  - Preprocessing: LabelEncoder, StandardScaler
  - Models: LinearRegression, LogisticRegression, RandomForestClassifier, KMeans
  - Metrics: Full sklearn.metrics suite

## Credits
@all rights goes to Amr, Nour, Asmaa
