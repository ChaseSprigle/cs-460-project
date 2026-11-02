# ML Imports
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import pipeline

MODEL_NAME = "facebook/bart-large-mnli"

# Filter for company relevance
bart_classifier = pipeline(
    "zero-shot-classification", 
    model = MODEL_NAME
)

# Extension of BART, analyzes market mood
finbert_analyzer = pipeline(
    "sentiment-analysis",
    model = "ProsusAI/finbert"
)

def is_category(classifier, post: str, accept: str, reject: str) -> bool:
    result = classifier(
        post,
        [accept, reject]
    )
    return result["labels"][0] == accept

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

# Dataset time is in Unix, so convert to readable time
tweets["post_date"] = pd.to_datetime(
    tweets["post_date"],
    unit="s"
)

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

sample_tweets = merged_tweets.head(100).copy()

sample_tweets = sample_tweets[
    sample_tweets["body"].notna() & 
    (sample_tweets["body"].str.strip() != "")
].copy()

sample_tweets["is_relevant"] = sample_tweets["body"].apply(
    lambda post: is_category(
        bart_classifier,
        post,
        "is about a company or its stock",
        "is unrelated to a company or its stock"
    )
)

relevant_tweets = sample_tweets[
    sample_tweets["is_relevant"]
].copy()

if not relevant_tweets.empty:
    sentiment_results = finbert_analyzer(
        relevant_tweets["body"].tolist(),
        batch_size=16,
        truncation = True
    )

    relevant_tweets["sentiment"] = [
        result["label"] for result in sentiment_results
    ]

    relevant_tweets["sentiment_score"] = [
        result["score"] for result in sentiment_results
    ]

    print(relevant_tweets[
        ["ticker_symbol", "body", "sentiment", "sentiment_score"]
    ].head(20))

    print(relevant_tweets["sentiment"].value_counts())

else:
    print("No relevant tweets found.")

# Run Random Forest here:
