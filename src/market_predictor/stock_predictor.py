# ML Imports
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import pipeline
from pathlib import Path

# Historical Market Data 
import yfinance as yf
SCRIPT_DIR = Path(__file__).resolve().parent          # src/market_predictor
PROJECT_ROOT = SCRIPT_DIR.parent.parent               # cs-460-project root
DATA_DIR = PROJECT_ROOT / "data"

def combine_split_files():
    tweet_csv_parts = [
        DATA_DIR / 'Tweet_Part_00.csv',
        DATA_DIR / 'Tweet_Part_01.csv',
        DATA_DIR / 'Tweet_Part_02.csv',
        DATA_DIR / 'Tweet_Part_03.csv',
        DATA_DIR / 'Tweet_Part_04.csv',
        DATA_DIR / 'Tweet_Part_05.csv',
        DATA_DIR / 'Tweet_Part_06.csv',
        DATA_DIR / 'Tweet_Part_07.csv',
        DATA_DIR / 'Tweet_Part_08.csv',
        DATA_DIR / 'Tweet_Part_09.csv',
        DATA_DIR / 'Tweet_Part_10.csv',
        DATA_DIR / 'Tweet_Part_11.csv',
        DATA_DIR / 'Tweet_Part_12.csv',
        DATA_DIR / 'Tweet_Part_13.csv',
        DATA_DIR / 'Tweet_Part_14.csv',
        DATA_DIR / 'Tweet_Part_15.csv',
        DATA_DIR / 'Tweet_Part_16.csv',
        DATA_DIR / 'Tweet_Part_17.csv',
        DATA_DIR / 'Tweet_Part_18.csv',
    ];

    with open(DATA_DIR / 'Tweet.csv', 'w') as outfile:
        for fname in tweet_csv_parts:
            with open(fname) as infile:
                for line in infile:
                    outfile.write(line)

    company_tweet_csv_parts = [
        DATA_DIR / 'Company_Tweet_Part_00.csv',
        DATA_DIR / 'Company_Tweet_Part_01.csv',
        DATA_DIR / 'Company_Tweet_Part_02.csv',
        DATA_DIR / 'Company_Tweet_Part_03.csv',
        DATA_DIR / 'Company_Tweet_Part_04.csv',
    ];

    with open(DATA_DIR / 'Company_Tweet.csv', 'w') as outfile:
        for fname in company_tweet_csv_parts:
            with open(fname) as infile:
                for line in infile:
                    outfile.write(line)

def do_analysis(test_name=None, results_file=None, random_seed=42, samples_per_month=10000, tweet_batch_size=500, forest_n_estimators=100, forest_max_depth=5, forest_min_samples_leaf=5, forest_n_jobs=-1, just_trends=False, just_tweets=False):
    if results_file != None:
        rfile_path = Path(results_file)
        rfile_path.parent.mkdir(parents=True, exist_ok=True)
        rfile = open(results_file, "w")
    else:
        rfile = sys.stdout

    if test_name != None:
        print(f'Now Performing Test: {test_name}')

    print('Test Parameters:', file=rfile)
    print(f'random_seed: {random_seed}', file=rfile)
    print(f'samples_per_month: {samples_per_month}', file=rfile)
    print(f'tweet_batch_size: {tweet_batch_size}', file=rfile)
    print(f'forest_n_estimators: {forest_n_estimators}', file=rfile)
    print(f'forest_max_depth: {forest_max_depth}', file=rfile)
    print(f'forest_min_samples_leaf: {forest_min_samples_leaf}', file=rfile)
    print(f'forest_n_jobs: {forest_n_jobs}', file=rfile)
    print(f'just_trends: {just_trends}', file=rfile)
    print(f'just_tweets: {just_tweets}', file=rfile)
    print(file=rfile)

    # Extension of BART, analyzes market mood
    # Financial Language Model (LLM)
    finbert_analyzer = pipeline(
        "sentiment-analysis",
        model="ProsusAI/finbert"
    )

    SCRIPT_DIR = Path(__file__).resolve().parent          # src/market_predictor
    PROJECT_ROOT = SCRIPT_DIR.parent.parent               # cs-460-project root

    # data directory
    DATA_DIR = PROJECT_ROOT / "data"

    # load google trends data
    trends_path = DATA_DIR / "google_trends.tsv"
    trends = pd.read_csv(trends_path, sep="\t")

    # Convert date
    trends["date"] = pd.to_datetime(
        trends["date"],
        format="%b %Y"
    )

    # Load Kaggle dataset
    companies = pd.read_csv(DATA_DIR / "Company.csv")
    tweets = pd.read_csv(DATA_DIR / "Tweet.csv")
    company_tweets = pd.read_csv(DATA_DIR / "Company_Tweet.csv")

    # Map Google Trends stock/company names to ticker_symbol and compute 1-month lagged interest
    company_name_map = (
        companies.assign(
            clean_name=companies["company_name"].astype(str).str.strip().str.lower()
        )
        .drop_duplicates(subset=["clean_name"])
        .set_index("clean_name")["ticker_symbol"]
    )

    stock_name_overrides = {
        "apple": "AAPL",
        "google": "GOOG",
        "amazon": "AMZN",
        "tesla": "TSLA",
        "microsoft": "MSFT",
    }

    trends["month"] = trends["date"].dt.to_period("M")
    trends["interest"] = pd.to_numeric(trends["interest"], errors="coerce")
    clean_stock = trends["stock"].astype(str).str.strip().str.lower()
    trends["ticker_symbol"] = (
        clean_stock
        .map(company_name_map)
        .fillna(clean_stock.map(stock_name_overrides))
    )
    trends = trends.dropna(subset=["ticker_symbol", "interest"]).copy()

    trends_monthly = (
        trends.groupby(["ticker_symbol", "month"], as_index=False)["interest"]
        .mean()
        .sort_values(["ticker_symbol", "month"])
        .reset_index(drop=True)
    )
    trends_monthly["trend_interest_lag1"] = (
        trends_monthly.groupby("ticker_symbol")["interest"].shift(1)
    )
    trends_features = trends_monthly[["ticker_symbol", "month", "trend_interest_lag1"]].copy()

    # Merge tweets with their corresponding companies
    merged_tweets = pd.merge(
        tweets,
        company_tweets,
        on="tweet_id",
        how="inner"
    )

    merged_tweets = pd.merge(
        merged_tweets,
        companies,
        on="ticker_symbol",
        how="left"
    )

    # Convert timestamps to readable dates
    merged_tweets["post_date"] = pd.to_datetime(
        merged_tweets["post_date"],
        unit="s"
    )

    # Create a month column
    merged_tweets["month"] = merged_tweets["post_date"].dt.to_period("M")

    # Randomly selecting up to 10000 tweets from each month
    sample_tweets = (
        merged_tweets
        .groupby("month", group_keys=False)
        .apply(
            lambda group: group.sample(
                n=min(len(group), samples_per_month),
                random_state=random_seed
            )
        )
        .reset_index(drop=True)
        .copy()
    )
    sample_tweets["month"] = sample_tweets["post_date"].dt.to_period("M")
    print("Total sampled tweets:", len(sample_tweets), file=rfile)
    print("Months represented:", sample_tweets["month"].nunique(), file=rfile)

    relevant_tweets = sample_tweets[
        sample_tweets["body"].notna() &
        (sample_tweets["body"].str.strip() != "")
    ].copy()

    # Get rid of duplicate associations
    relevant_tweets = relevant_tweets.drop_duplicates(
        subset=["tweet_id", "ticker_symbol"]
    ).copy()

    if not relevant_tweets.empty:

        print(f"Starting FinBERT on {len(relevant_tweets)} tweets...")
        sentiment_results = []

        for start in range(0, len(relevant_tweets), tweet_batch_size):
            end = min(start + tweet_batch_size, len(relevant_tweets))
            batch = relevant_tweets["body"].iloc[start:end].tolist()

            results = finbert_analyzer(
                batch,
                batch_size=64,
                truncation=True
            )

            sentiment_results.extend(results)

            print(f"Processed {end}/{len(relevant_tweets)} tweets")

        relevant_tweets["sentiment"] = [
            result["label"] for result in sentiment_results
        ]

        relevant_tweets["sentiment_score"] = [
            result["score"] for result in sentiment_results
        ]

        print("\nSentiment counts:", file=rfile)
        print(relevant_tweets["sentiment"].value_counts(), file=rfile)

        relevant_tweets["date"] = (
            relevant_tweets["post_date"].dt.normalize()
        )

        daily_sentiment = (
            relevant_tweets
            .groupby(["ticker_symbol", "date", "sentiment"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )

        # 0 values for sentiment in non-existent column
        for sentiment in ["positive", "negative", "neutral"]:
            if sentiment not in daily_sentiment.columns:
                daily_sentiment[sentiment] = 0

        # Calculate total tweets per company per day
        daily_sentiment["tweet_count"] = (
            daily_sentiment["positive"]
            + daily_sentiment["negative"]
            + daily_sentiment["neutral"]
        )

        daily_sentiment["positive_ratio"] = (
            daily_sentiment["positive"] / daily_sentiment["tweet_count"]
        )

        daily_sentiment["negative_ratio"] = (
            daily_sentiment["negative"] / daily_sentiment["tweet_count"]
        )

        print("\nDaily sentiment summary:", file=rfile)
        print(daily_sentiment.head(20), file=rfile)

        print(relevant_tweets[
            ["ticker_symbol", "body", "sentiment", "sentiment_score"]
        ].head(20), file=rfile)

        tickers = daily_sentiment["ticker_symbol"].unique()

        start_date = daily_sentiment["date"].min().strftime("%Y-%m-%d")
        end_date = (
            daily_sentiment["date"].max() + pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d")

        all_prices = []

        for ticker in tickers:
            print(f"Downloading {ticker}...", file=rfile)
            history = yf.Ticker(ticker).history(
                start=start_date,
                end=end_date,
                auto_adjust=False
            )

            if not history.empty:
                history.index = history.index.tz_localize(None)
                history = history.rename_axis("date").reset_index()

                history["date"] = pd.to_datetime(history["date"]).dt.normalize()
                history["ticker_symbol"] = ticker

                all_prices.append(history)

        if all_prices:
            stock_prices = pd.concat(all_prices, ignore_index=True)
            stock_prices = stock_prices.sort_values(["ticker_symbol", "date"]).reset_index(drop=True)
            stock_prices["next_day_close"] = stock_prices.groupby("ticker_symbol")["Close"].shift(-1)

        print("\nStock price data:", file=rfile)
        print(stock_prices.head(), file=rfile)

        combined_data = pd.merge(
            stock_prices,
            daily_sentiment,
            on=["ticker_symbol", "date"],
            how="inner"
        )

        # Merge lagged monthly Google Trends interest onto combined_data
        combined_data["month"] = combined_data["date"].dt.to_period("M")
        combined_data = pd.merge(
            combined_data,
            trends_features,
            on=["ticker_symbol", "month"],
            how="left"
        )
        combined_data["trend_interest_lag1"] = combined_data["trend_interest_lag1"].fillna(0.0)

        # Information about our dataset
        print("\nCombined dataset:", file=rfile)
        print(combined_data.head(), file=rfile)
        print("\nDataset shape:", combined_data.shape, file=rfile)
        print(relevant_tweets["sentiment"].value_counts(), file=rfile)

        print("\nTweet date range:", file=rfile)
        print(relevant_tweets["post_date"].min(), file=rfile)
        print(relevant_tweets["post_date"].max(), file=rfile)

        print("\nSentiment rows per company:", file=rfile)
        print(daily_sentiment.groupby("ticker_symbol").size(), file=rfile)

        print("\nCombined rows per company:", file=rfile)
        print(combined_data.groupby("ticker_symbol").size(), file=rfile)

        print("\nCombined date range:", file=rfile)
        print(combined_data["date"].min(), file=rfile)
        print(combined_data["date"].max(), file=rfile)

    else:
        print("No relevant tweets found.", file=rfile)

    # Run Random Forest here:

    #sort data by company and date to ensure proper time series order
    combined_data = combined_data.sort_values(["ticker_symbol", "date"]).reset_index(drop=True)

    if just_trends and just_tweets:
        features = ["positive_ratio", "negative_ratio", "tweet_count", "trend_interest_lag1", "Open", "High", "Low", "Close", "Volume"]
    elif just_trends:
        features = ["positive_ratio", "negative_ratio", "trend_interest_lag1", "Open", "High", "Low", "Close", "Volume"]
    elif just_tweets:
        features = ["positive_ratio", "negative_ratio", "tweet_count", "Open", "High", "Low", "Close", "Volume"]
    else:
        features = ["positive_ratio", "negative_ratio", "tweet_count", "trend_interest_lag1", "Open", "High", "Low", "Close", "Volume"]

    #drop rows with NaN values in next_day_close (last day for each company)
    model_data = (combined_data.dropna(subset=["next_day_close"] + features).sort_values(["date", "ticker_symbol"]).reset_index(drop=True))
    model_data["target"] = (model_data["next_day_close"] > model_data["Close"]).astype(int)

    #split in order by cutoff date across all companies
    unique_dates = np.sort(model_data["date"].unique())
    split_idx = int(len(unique_dates) * 0.8)
    cutoff_date = unique_dates[split_idx]

    train_mask = model_data["date"] < cutoff_date
    test_mask = model_data["date"] >= cutoff_date

    x_train = model_data.loc[train_mask, features]
    y_train = model_data.loc[train_mask, "target"]
    x_test = model_data.loc[test_mask, features]
    y_test = model_data.loc[test_mask, "target"]

    #train random forest model
    rf_classifer = RandomForestClassifier(n_estimators=forest_n_estimators,max_depth=forest_max_depth, min_samples_leaf=forest_min_samples_leaf, class_weight=None,random_state=random_seed,n_jobs=forest_n_jobs)
    rf_classifer.fit(x_train, y_train)

    #make predictions
    y_pred = rf_classifer.predict(x_test)

    print("Random Forest Results:", file=rfile)
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}\n", file=rfile)
    print("Classification Report:\n", classification_report(y_test, y_pred), file=rfile)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred), file=rfile)

    #Feature analysis
    feature_importances = pd.Series(
        rf_classifer.feature_importances_, index=features
    ).sort_values(ascending=False)
    print("\nFeature Importances:\n", feature_importances, file=rfile)

combine_split_files()

do_analysis(
        test_name="All Data Test",
        results_file="results/all_data_results.txt",
        random_seed=42,
        samples_per_month=50,
        tweet_batch_size=500,
        forest_n_estimators=500,
        forest_max_depth=2,
        forest_min_samples_leaf=5,
        forest_n_jobs=-1,
)

do_analysis(
        test_name="Tweet Only Test",
        results_file="results/tweet_only_results.txt",
        random_seed=42,
        samples_per_month=50,
        tweet_batch_size=500,
        forest_n_estimators=500,
        forest_max_depth=2,
        forest_min_samples_leaf=5,
        forest_n_jobs=-1,
        just_tweets=True,
)

do_analysis(
        test_name="Trends Only Test",
        results_file="results/trends_only_results.txt",
        random_seed=42,
        samples_per_month=50,
        tweet_batch_size=500,
        forest_n_estimators=500,
        forest_max_depth=2,
        forest_min_samples_leaf=5,
        forest_n_jobs=-1,
        just_trends=True,
)
