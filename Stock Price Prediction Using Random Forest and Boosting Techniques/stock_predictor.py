import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def fetch_data(ticker, start_date, end_date):
    """
    Fetch historical stock data using yfinance.
    """
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        if data.empty:
            return None
        
        # Flatten MultiIndex columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
            
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def preprocess_data(data):
    """
    Preprocess the raw stock data.
    """
    if data is None or data.empty:
        return None
    
    # Reset index to have Date as a column
    df = data.reset_index()
    
    # Ensure Date is datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by date
    df = df.sort_values('Date')
    
    # Handle missing values
    df = df.ffill().dropna()
    
    return df

def add_features(df):
    """
    Add technical indicators and features to the dataframe.
    """
    df = df.copy()
    
    # Moving Average (MA)
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    
    # Exponential Moving Average (EMA)
    df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
    
    # Previous day close (lag feature)
    df['Prev_Close'] = df['Close'].shift(1)
    
    # Daily return
    df['Daily_Return'] = df['Close'].pct_change()
    
    # Target: Next day's closing price
    df['Target'] = df['Close'].shift(-1)
    
    # Drop rows with NaN values created by rolling windows and shift
    df = df.dropna()
    
    return df

def train_and_evaluate(df):
    """
    Train and evaluate Random Forest and XGBoost models.
    """
    features = ['Close', 'Open', 'High', 'Low', 'Volume', 'MA_10', 'MA_50', 'EMA_10', 'Prev_Close', 'Daily_Return']
    X = df[features]
    y = df['Target']
    
    # Train-test split (80-20)
    # Using shuffle=False because it's time-series data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    
    # XGBoost
    xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)
    
    models_metrics = {
        'Random Forest': {
            'MAE': mean_absolute_error(y_test, rf_preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, rf_preds)),
            'R2': r2_score(y_test, rf_preds),
            'Predictions': rf_preds,
            'Model': rf_model
        },
        'XGBoost': {
            'MAE': mean_absolute_error(y_test, xgb_preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, xgb_preds)),
            'R2': r2_score(y_test, xgb_preds),
            'Predictions': xgb_preds,
            'Model': xgb_model
        }
    }
    
    return models_metrics, y_test, features

def get_feature_importance(model, features):
    """
    Get feature importance from a trained model.
    """
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({'Feature': features, 'Importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
    return feature_importance_df

def generate_signals(current_price, predicted_price):
    """
    Generate Buy/Sell signal based on predicted price.
    """
    if predicted_price > current_price:
        return "BUY"
    else:
        return "SELL"

if __name__ == "__main__":
    # Basic fetch test
    ticker = "TCS.NS"
    start = "2020-01-01"
    end = "2024-01-01"
    raw_data = fetch_data(ticker, start, end)
    if raw_data is not None:
        print(f"Fetched {len(raw_data)} rows for {ticker}")
        processed_data = preprocess_data(raw_data)
        featured_data = add_features(processed_data)
        
        metrics, y_test, feature_names = train_and_evaluate(featured_data)
        
        for model_name, m in metrics.items():
            print(f"\n{model_name} Metrics:")
            print(f"MAE: {m['MAE']:.4f}")
            print(f"RMSE: {m['RMSE']:.4f}")
            print(f"R2 Score: {m['R2']:.4f}")
            
            # Feature Importance
            fi = get_feature_importance(m['Model'], feature_names)
            print(f"Top 3 Features:\n{fi.head(3)}")
            
        # Signal for the last day
        last_row = featured_data.iloc[-1:]
        last_features = last_row[feature_names]
        
        for model_name, m in metrics.items():
            pred = m['Model'].predict(last_features)[0]
            signal = generate_signals(last_row['Close'].values[0], pred)
            print(f"\n{model_name} Prediction for next day: {pred:.2f}")
            print(f"Signal: {signal}")
    else:
        print("Failed to fetch data")
