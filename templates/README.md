# IPL Player Auction Price Prediction System

Innomatics Research Labs · Machine Learning Project (4-Sprint Methodology)

## 1. Problem statement
Can a player's auction price (₹ Crore) be predicted from historical performance and profile data? This is a **regression** problem (target: `Auction_Price ( in Cr )`).

## 2. Dataset
`data/IPL_Auction_Player_Performance_Analytics.csv`: 12,000 rows, 13 columns, no missing values or duplicates.

## 3. Approach
| Sprint | What was done |
|---|---|
| 1 | Loading, inspection, cleaning, EDA, IQR outlier capping, One-Hot encoding, scaling (train only), 80/20 split |
| 2 | Dummy + Linear Regression baseline, Decision Tree, Random Forest, Gradient Boosting; MAE / RMSE / R²; overfitting check |
| 3 | 8 engineered features, feature selection (correlation, importance, RFE), GridSearchCV / RandomizedSearchCV, final model |
| 4 | One scikit-learn `Pipeline` (raw row in, price out), Streamlit app, deployment |

## 4. Results (2,400 unseen test players)
| Model | MAE (Cr) | RMSE (Cr) | R² |
|---|---|---|---|
| Predict the average price | 2.978 | 3.648 | 0.000 |
| Baseline: Linear Regression | 2.980 | 3.651 | -0.002 |
| **Final: tuned Gradient Boosting** | **2.977** | **3.647** | **0.001** |

**Honest conclusion:** no feature in this dataset is related to auction price (all correlations are below 0.01, and no category differs significantly in mean price). The final model therefore performs the same as predicting the average price. The pipeline is complete and reusable; a dataset with real price drivers (previous auction price, recent form, international caps) is needed for a useful model.

## 5. Project structure
```
project/
├── data/               raw CSV (+ processed/ with cleaned, encoded and split files)
├── notebooks/          full analysis notebook (all sprints)
├── src/
│   ├── preprocessing.py   cleaning, feature engineering, build_pipeline()
│   ├── train.py           trains, evaluates and saves models/model.pkl
│   └── predict.py         predict_price() helper
├── models/             model.pkl (full pipeline), metrics.json, scalers
├── app/app.py          Streamlit app
├── reports/            EDA report, graphs, result tables
├── requirements.txt
└── README.md
```

## 6. How to run
```bash
pip install -r requirements.txt
python src/train.py              # trains and saves models/model.pkl
python src/predict.py            # example prediction
streamlit run app/app.py         # opens http://localhost:8501
```

## 7. Deployment
Push to GitHub, then create an app on share.streamlit.io with main file `app/app.py`.
