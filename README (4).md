# StockSense

A Streamlit dashboard that forecasts short-term **risk** (size of price moves), not price direction, for five NSE stocks.

**Live app:** https://stocksense-nczy3s3agof9hb3gs6uveu.streamlit.app/

## Why risk and not price?
In earlier experiments on Reliance:
- A Random Forest predicting next-day price (MAE ₹30.88) did worse than "tomorrow = today" (₹13.44).
- Predicting returns lowered its error to ₹13.55, still not better than that baseline.
- No model tested did meaningfully better than a coin flip on up/down direction.

The code for these earlier experiments is not yet in this repository.

## Method
- **Data:** daily prices from 2015, Yahoo Finance via `yfinance`
- **Target:** average absolute daily return over the next 5 trading days
- **Features:** log of the 5, 21 and 63-day standard deviation of returns
- **Model:** linear regression (HAR-style)
- **Baselines:** training average, last 5-day average, EWMA, Vol21 persistence
- **Testing:** chronological 80/20 split and 5-fold walk-forward, with a 5-day gap to prevent leakage

Current scores are on the app's **Model comparison** page.

## Pages
Market view, Risk forecast, Model comparison, Direction reality check, About

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- Forecasting skill is modest.
- Uses price history only: no news or company data.
- Five large-cap stocks only.

*Educational project. Not financial advice.*
