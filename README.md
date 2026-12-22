# 🏏 IPL Player Auction Price Prediction

> ## ⚠️ Educational project only
> This project is made **only for learning** (Innomatics Research Labs, Machine Learning course).
> It is **not a real tool**. Do **not** use it to bid, to value real players, or to make any money decision.
> It does not use live or real-time data. The numbers it shows are only examples.

## What is this project?
In the IPL auction, teams pay a lot of money for players. This project asks a simple question:

**Can we guess a player's auction price from his stats (runs, wickets, age, experience, and so on)?**

You enter a player's details in a small web app, and the app shows an estimated price in crore rupees (Cr).

## Important: how good is the model?
Not good, and that is an honest result.

- I tested the model on **2,400 players it had never seen**.
- Its average mistake is about **3 Cr**. That is the **same** as always guessing the average price (about 3.7 Cr).
- In this dataset, a player's stats have almost **no link** with the price. For example, the highest correlation with price is below 0.01.
- So the model **cannot really predict** the price. It was still a good way to practise the full machine learning process.

With better data (for example the player's previous auction price or recent form), the same code could give much better results.

## Dataset
- File: `data/IPL_Auction_Player_Performance_Analytics.csv`
- 12,000 players, 13 columns, no missing values
- Columns: name, age, country, role, matches, experience, runs, strike rate, wickets, economy, batting average, team preference, and **auction price in Cr (the target)**

## How I built it (4 sprints)
| Sprint | What I did |
|---|---|
| 1. Data | Loaded and cleaned the data, made graphs (EDA), handled outliers, encoded text columns, scaled numbers, split into train and test |
| 2. Models | Tried Linear Regression, Decision Tree, Random Forest and Gradient Boosting, and compared them with a "guess the average" model |
| 3. Improve | Made new features, removed weak features, tuned settings (GridSearchCV and RandomizedSearchCV), chose the final model |
| 4. Deploy | Put everything in one scikit-learn pipeline and built a Streamlit web app |

## Results (on 2,400 unseen players)
| Model | Average mistake (MAE) | R² score |
|---|---|---|
| Always guess the average price | 2.98 Cr | 0.000 |
| Linear Regression (baseline) | 2.98 Cr | -0.002 |
| **Final: Gradient Boosting (tuned)** | **2.98 Cr** | **0.001** |

R² close to 0 means the model explains almost nothing. Decision Tree and Random Forest did worse because they **overfit** (they remembered the training data instead of learning a pattern).

## Project structure
```
├── data/            original CSV (and processed files)
├── notebooks/       full notebook with all steps
├── src/
│   ├── preprocessing.py   cleaning, new features, pipeline
│   ├── train.py           trains and saves the model
│   └── predict.py         predicts the price for one player
├── models/          saved model (model.pkl) and scores
├── app/app.py       the Streamlit web app
├── reports/         graphs, EDA report, result tables
├── requirements.txt
└── README.md
```

## How to run it on your computer
1. Install Python (Anaconda is fine) and download this project.
2. Open a terminal in the project folder and install the packages:
   ```
   pip install -r requirements.txt
   ```
3. (Optional) Train the model again:
   ```
   python src/train.py
   ```
4. Start the app:
   ```
   streamlit run app/app.py
   ```
   Your browser opens at `http://localhost:8501`.

## Live demo
👉[Open the live app](https://ipl-auction-price-predictor.streamlit.app/)
<img width="1171" height="741" alt="image" src="https://github.com/user-attachments/assets/92da1fd9-c807-4414-8a69-bc882aa8b6a6" />

## Tools used
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Jupyter Notebook, Git and GitHub.

## What I learned
- The full machine learning steps: data cleaning, EDA, models, tuning, saving and deploying
- Why we need a simple baseline (a model that only guesses the average) to check if a model is useful
- What overfitting looks like
- That a good process does not always give a good score, because the data must have real patterns

## Author
**G. Uma Mahesh**, Innomatics Research Labs, Batch 529
