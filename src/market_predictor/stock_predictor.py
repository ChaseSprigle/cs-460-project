# ML Imports
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import pipeline

# Historical Market Data (Not sure if we are allowed to use this, but we'll ask)
import yfinance as yf 

# Extension of BART, analyzes market mood
# Financial Language Model (LLM)
finbert_analyzer = pipeline(
    "sentiment-analysis",
    model = "ProsusAI/finbert"
)

# Load in google trends data
trends = pd.read_csv("google_trends.tsv", sep="\t")

# Convert date 
trends["date"] = pd.to_datetime(
    trends["date"],
    format = "%b %Y"
)

# Load in kaggle datset - NEED TO FIGURE OUT HOW TO CONDENSE THESE FILES
companies = pd.read_csv("data/Company.csv")
tweets = pd.read_csv("data/Tweet.csv")
company_tweets = pd.read_csv("data/Company_Tweet.csv")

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

# Randomly selecting up to 100 tweets from each month
sample_tweets = (
    merged_tweets
    .groupby("month", group_keys=False)
    .apply(
        lambda group: group.sample(
            n=min(len(group), 100),
            random_state=42
        )
    )
    .reset_index(drop=True)
    .copy()
)
sample_tweets["month"] = sample_tweets["post_date"].dt.to_period("M")
print("Total sampled tweets:", len(sample_tweets))
print("Months represented:", sample_tweets["month"].nunique())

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

    batch_size = 500

    for start in range(0, len(relevant_tweets), batch_size):
        end = min(start + batch_size, len(relevant_tweets))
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

    print("\nSentiment counts:")
    print(relevant_tweets["sentiment"].value_counts())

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
    
        print("\nDaily sentiment summary:")
        print(daily_sentiment.head(20))
    

    print(relevant_tweets[
        ["ticker_symbol", "body", "sentiment", "sentiment_score"]
    ].head(20))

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

    print("\nStock price data:")
    print(stock_prices.head())

    combined_data = pd.merge(
        stock_prices,
        daily_sentiment,
        on=["ticker_symbol", "date"],
        how="inner"
    )

    # Information about our dataset
    print("\nCombined dataset:")
    print(combined_data.head())
    print("\nDataset shape:", combined_data.shape)
    print(relevant_tweets["sentiment"].value_counts())

    print("\nTweet date range:")
    print(relevant_tweets["post_date"].min())
    print(relevant_tweets["post_date"].max())

    print("\nSentiment rows per company:")
    print(daily_sentiment.groupby("ticker_symbol").size())

    print("\nCombined rows per company:")
    print(combined_data.groupby("ticker_symbol").size())

    print("\nCombined date range:")
    print(combined_data["date"].min())
    print(combined_data["date"].max())

else:
    print("No relevant tweets found.")

# Run Random Forest here:
