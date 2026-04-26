import streamlit as st
import pandas as pd
from datetime import date
from stock_predictor import fetch_data, preprocess_data, add_features, train_and_evaluate, get_feature_importance, generate_signals
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Stock Price Predictor", layout="wide")

st.title("📊 Stock Price Prediction Using Random Forest and Boosting")

# Sidebar
st.sidebar.header("User Input Features")

# Multiple stocks selection
stock_options = ["TCS.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", "AAPL", "MSFT", "GOOGL"]
selected_stocks = st.sidebar.multiselect("Select Stock Tickers", stock_options, default=["TCS.NS"])

start_date = st.sidebar.date_input("Start Date", date(2020, 1, 1))
end_date = st.sidebar.date_input("End Date", date(2024, 1, 1))

if st.sidebar.button("Predict"):
    if not selected_stocks:
        st.error("Please select at least one stock.")
    else:
        for ticker in selected_stocks:
            st.header(f"Results for {ticker}")
            
            with st.spinner(f"Fetching and processing data for {ticker}..."):
                raw_data = fetch_data(ticker, start_date, end_date)
                
                if raw_data is not None:
                    df = preprocess_data(raw_data)
                    df_featured = add_features(df)
                    
                    # Display Raw Data
                    st.subheader(f"Recent Data for {ticker}")
                    st.write(df_featured.tail())
                    
                    # Training
                    metrics, y_test, features = train_and_evaluate(df_featured)
                    
                    # Comparison Table
                    st.subheader("Model Comparison Metrics")
                    comparison_data = []
                    for model_name, m in metrics.items():
                        comparison_data.append({
                            "Model": model_name,
                            "MAE": f"{m['MAE']:.2f}",
                            "RMSE": f"{m['RMSE']:.2f}",
                            "R2 Score": f"{m['R2']:.4f}"
                        })
                    st.table(pd.DataFrame(comparison_data))
                    
                    # Signals and Next Day Prediction
                    st.subheader("Next Day Prediction and Signals")
                    col1, col2 = st.columns(2)
                    
                    last_row = df_featured.iloc[-1:]
                    last_features = last_row[features]
                    current_price = last_row['Close'].values[0]
                    
                    for i, (model_name, m) in enumerate(metrics.items()):
                        pred = m['Model'].predict(last_features)[0]
                        signal = generate_signals(current_price, pred)
                        
                        target_col = col1 if i == 0 else col2
                        with target_col:
                            st.metric(label=f"{model_name} Prediction", value=f"{pred:.2f}")
                            st.write(f"**Signal:** {signal}")
                    
                    # Visualizations
                    st.subheader("Visualizations")
                    
                    # Actual vs Predicted
                    st.write("### Actual vs Predicted Price")
                    fig_preds, ax_preds = plt.subplots(figsize=(12, 6))
                    # Align y_test indices with Dates if possible, but y_test is a series with numeric index from split
                    # We can use the last 20% of the date column
                    test_dates = df_featured['Date'].iloc[-len(y_test):]
                    
                    ax_preds.plot(test_dates, y_test.values, label='Actual Price', color='blue')
                    for model_name, m in metrics.items():
                        ax_preds.plot(test_dates, m['Predictions'], label=f'{model_name} Predicted')
                    
                    ax_preds.set_title(f"Actual vs Predicted Closing Prices for {ticker}")
                    ax_preds.set_xlabel("Date")
                    ax_preds.set_ylabel("Price")
                    ax_preds.legend()
                    plt.xticks(rotation=45)
                    st.pyplot(fig_preds)
                    
                    # Feature Importance
                    st.write("### Feature Importance")
                    col_fi1, col_fi2 = st.columns(2)
                    for i, (model_name, m) in enumerate(metrics.items()):
                        fi_df = get_feature_importance(m['Model'], features)
                        fig_fi, ax_fi = plt.subplots(figsize=(8, 6))
                        sns.barplot(x='Importance', y='Feature', data=fi_df, ax=ax_fi, palette='viridis')
                        ax_fi.set_title(f"Feature Importance - {model_name}")
                        
                        target_col_fi = col_fi1 if i == 0 else col_fi2
                        with target_col_fi:
                            st.pyplot(fig_fi)
                    
                else:
                    st.error(f"Could not fetch data for {ticker}. Please check the ticker symbol or date range.")
else:
    st.info("Select stock(s) and click 'Predict' to see the results.")
