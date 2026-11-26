# ML Imports
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import pipeline
from sklearn.model_selection import train_test_split
from pathlib import Path
import sys

# Historical Market Data (Not sure if we are allowed to use this, but we'll ask)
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

def do_analysis(test_name=None, results_file=None, random_seed=42, samples_per_month=10000, tweet_batch_size=500):
    if test_name != None:
        print(f'Now Performing Test: {test_name}')

    print('Test Parameters:', file=rfile)
    print(f'random_seed: {random_seed}', file=rfile)
    print(f'samples_per_month: {samples_per_month}', file=rfile)
    print(f'tweet_batch_size: {tweet_batch_size}', file=rfile)

    # Extension of BART, analyzes market mood
    # Financial Language Model (LLM)
    finbert_analyzer = pipeline(
        "sentiment-analysis",
        model = "ProsusAI/finbert"
    )
    """ 
    # Load in google trends data
    trends = pd.read_csv("google_trends.tsv", sep="\t")

    # Convert date 
    trends["date"] = pd.to_datetime(
        trends["date"],
        format = "%b %Y"
    )

    # Load in kaggle datset - NEED TO FIGURE OUT HOW TO CONDENSE THESE FILES
    companies = pd.read_csv("Company.csv")
    tweets = pd.read_csv("Tweet.csv")
    company_tweets = pd.read_csv("Company_Tweet.csv")
    """

    if results_file != None:
        rfile_path = Path(results_file)
        rfile_path.parent.mkdir(parents=True, exist_ok=True)
        rfile = open(results_file, "w")
    else:
        rfile = sys.stdout


    #load google trends data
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
                batch_size = 64,
                truncation = True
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
        
            # O values for sentiment in non-existent column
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
            daily_sentiment["date"].max() + pd.Timedelta(days = 1)
        ).strftime("%Y-%m-%d")

        all_prices = []

        for ticker in tickers:
            print(f"Downloading {ticker}...")
            history = yf.Ticker(ticker).history(
                start = start_date, 
                end = end_date,
                auto_adjust = False
            )

            if not history.empty:
                history.index = history.index.tz_localize(None)
                history = history.rename_axis("date").reset_index()

                history["date"] = pd.to_datetime(history["date"]).dt.normalize()
                history["ticker_symbol"] = ticker

                all_prices.append(history)

        if all_prices:
            stock_prices = pd.concat(all_prices, ignore_index=True)

        print("\nStock price data:", file=rfile)
        print(stock_prices.head())

        combined_data = pd.merge(
            stock_prices,
            daily_sentiment,
            on=["ticker_symbol", "date"],
            how="inner"
        )

        # Information about our dataset
        print("\nCombined dataset:", file=rfile)
        print(combined_data.head())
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
    combined_data = combined_data.sort_values(["ticker_symbol","date"]).reset_index(drop=True)

    #returns 1 if the next day's closing price is higher than today's, else 0
    combined_data["next_day_close"] = combined_data.groupby("ticker_symbol")["Close"].shift(-1)
    combined_data["target"] = (combined_data["next_day_close"] > combined_data["Close"]).astype(int)

    #drop rows with NaN values in the target column (last day for each company)
    model_data = combined_data.dropna(subset=["target"]).copy()

    features = ["positive_ratio", "negative_ratio", "tweet_count", "Close", "Volume"] 

    x = model_data[features]
    y = model_data["target"]

    #split data into training and testing sets using shuffle=False to maintain time series order
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=False)

    #train random forest model
    rf_classifer = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=random_seed)
    rf_classifer.fit(x_train, y_train)

    #make predictions
    y_pred = rf_classifer.predict(x_test)

    print("Random Forest Results:", file=rfile)
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}\n", file=rfile)
    print("Classification Report:\n", classification_report(y_test, y_pred), file=rfile)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred), file=rfile)

    #feature analysis
    feature_importances = pd.Series(
        rf_classifer.feature_importances_, index=features
    ).sort_values(ascending=False)
    print("\nFeature Importances:\n", feature_importances, file=rfile)

combine_split_files()

do_analysis(
        test_name="Default Test",
        results_file="results/default_results.txt",
        random_seed=42,
        samples_per_month=10000,
        tweet_batch_size=500,
)

do_analysis(
        test_name="Seed Change Test 1",
        results_file="results/seed_change_test_1_results.txt",
        random_seed=107,
        samples_per_month=10000,
        tweet_batch_size=500,
)

do_analysis(
        test_name="Seed Change Test 2",
        results_file="results/seed_change_test_2_results.txt",
        random_seed=33445566,
        samples_per_month=10000,
        tweet_batch_size=500,
)

do_analysis(
        test_name="Sample Change Test 1",
        results_file="results/sample_change_test_1_results.txt",
        random_seed=42,
        samples_per_month=1000,
        tweet_batch_size=500,
)

do_analysis(
        test_name="Sample Change Test 2",
        results_file="results/sample_change_test_2_results.txt",
        random_seed=42,
        samples_per_month=100000,
        tweet_batch_size=500,
)

do_analysis(
        test_name="Batch Change Test 1",
        results_file="results/batch_change_test_1_results.txt",
        random_seed=42,
        samples_per_month=10000,
        tweet_batch_size=250,
)

do_analysis(
        test_name="Batch Change Test 2",
        results_file="results/batch_change_test_2_results.txt",
        random_seed=42,
        samples_per_month=10000,
        tweet_batch_size=1000,
)
