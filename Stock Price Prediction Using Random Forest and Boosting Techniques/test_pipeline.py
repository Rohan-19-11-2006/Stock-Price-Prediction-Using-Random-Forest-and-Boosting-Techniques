from stock_predictor import fetch_data, preprocess_data, add_features, train_and_evaluate, get_feature_importance, generate_signals
import pandas as pd

def test_pipeline(tickers):
    for ticker in tickers:
        print(f"\n--- Testing pipeline for {ticker} ---")
        raw_data = fetch_data(ticker, "2020-01-01", "2024-01-01")
        if raw_data is None:
            print(f"FAILED: Could not fetch data for {ticker}")
            continue
            
        df = preprocess_data(raw_data)
        df_featured = add_features(df)
        print(f"Data processed, shape: {df_featured.shape}")
        
        metrics, y_test, features = train_and_evaluate(df_featured)
        print(f"Models trained. Random Forest R2: {metrics['Random Forest']['R2']:.4f}")
        print(f"XGBoost R2: {metrics['XGBoost']['R2']:.4f}")
        
        last_row = df_featured.iloc[-1:]
        current_price = last_row['Close'].values[0]
        for model_name, m in metrics.items():
            pred = m['Model'].predict(last_row[features])[0]
            signal = generate_signals(current_price, pred)
            print(f"{model_name} signal: {signal} (Current: {current_price:.2f}, Pred: {pred:.2f})")
            
        fi = get_feature_importance(metrics['Random Forest']['Model'], features)
        print(f"Top feature: {fi.iloc[0]['Feature']}")

if __name__ == "__main__":
    test_pipeline(["TCS.NS", "AAPL", "GOOGL"])
