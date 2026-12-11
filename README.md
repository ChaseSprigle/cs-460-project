# CS 460 : Stock Market Prediction Using Social Media, Google Trends, and Machine Learning

## Group 1 : Bhavana Dakshinamoorthy, Rachel Ogbonna, Tyler Soden, Chase Sprigle

## Project Overview

This project explores whether social media sentiment and Google search interest can help predict stock market movements.

It combines Twitter data, Google Trends search-interest data, and historical stock prices to train a Random Forest classifier that predicts whether a company's stock closing price will increase or decrease on the next trading day.

The project uses FinBERT, a financial language model, to analyze the sentiment of tweets and extract information about public opinion toward different companies.

## Technologies Used

- **Python** – Main programming language.
- **Pandas** – Data cleaning, manipulation, and aggregation.
- **NumPy** – Numerical operations.
- **FinBERT (Hugging Face Transformers)** – Financial sentiment analysis of tweets.
- **Scikit-learn** – Random Forest classification and model evaluation.
- **yfinance** – Downloading historical stock market data.
- **Google Trends** – Measuring public search interest.
- **Matplotlib** – Visualizing model results and feature importance.

## Data Sources

### 1. Twitter Dataset

The project uses the Kaggle dataset [Tweets about the Top Companies from 2015 to 2020](https://www.kaggle.com/datasets/omermetinn/tweets-about-the-top-companies-from-2015-to-2020).

The dataset contains tweets associated with publicly traded companies.

The project uses three files:

- `Tweet.csv`
- `Company_Tweet.csv`
- `Company.csv`

### 2. Google Trends

Google Trends provides monthly search-interest data for the companies being analyzed.

Search-interest values are normalized on a scale from 0 to 100, with higher values representing greater relative search interest.

The project uses the previous month's search interest as a feature in the prediction model.

### 3. Historical Stock Prices

Historical stock market data is downloaded using Yahoo Finance through the `yfinance` Python library.

The project analyzes these companies:

| Company | Ticker |
|---|---|
| Apple | AAPL |
| Amazon | AMZN |
| Alphabet (Google) | GOOGL |
| Microsoft | MSFT |
| Tesla | TSLA |

## Project Pipeline

The prediction process consists of the following steps:

1. **Data Loading:** Load Twitter, company information, and Google Trends datasets.
2. **Data Cleaning:** Merge tweet information with company tickers, convert timestamps, remove empty tweets, and eliminate duplicate tweet-company associations.
3. **Tweet Sampling:** Randomly sample up to 100 tweets per month to reduce processing time.
4. **Sentiment Analysis:** Use FinBERT to classify tweets as positive, negative, or neutral.
5. **Sentiment Aggregation:** Group tweet sentiment by company and date to calculate sentiment counts, ratios, and total tweet counts.
6. **Google Trends Processing:** Map company names to stock tickers, calculate monthly search-interest averages, and create a one-month lagged feature.
7. **Stock Data Integration:** Download historical stock prices and combine them with daily sentiment and Google Trends data.
8. **Feature Engineering:** Prepare the input features and create a binary target indicating whether the next trading day's closing price increases or decreases.
9. **Model Training:** Train a Random Forest classifier using a chronological training and testing split.
10. **Evaluation:** Evaluate predictions using accuracy, precision, recall, F1-score, a confusion matrix, and feature importance.

## Features

The Random Forest model uses nine input features.

| Feature | Description |
|---|---|
| `positive_ratio` | Percentage of daily tweets classified as positive. |
| `negative_ratio` | Percentage of daily tweets classified as negative. |
| `tweet_count` | Total number of tweets for a company on a given day. |
| `trend_interest_lag1` | Previous month's Google Trends search interest. |
| `Open` | Stock opening price. |
| `High` | Highest stock price during the trading day. |
| `Low` | Lowest stock price during the trading day. |
| `Close` | Stock closing price. |
| `Volume` | Total number of shares traded during the day. |

## Machine Learning Model

The project uses a Random Forest Classifier from Scikit-learn.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees to classify stock price direction.

### Prediction Target

The model predicts whether the next trading day's closing price is higher than the current day's closing price.

- **Class 1:** Stock price increases.
- **Class 0:** Stock price decreases or stays the same.

### Training and Testing

The dataset is split chronologically:

- 80% of unique dates are used for training.
- 20% of unique dates are used for testing.

This preserves the time order of the data rather than randomly mixing past and future observations.

### Feature Importance

The feature importance results indicate how much each feature contributed to the Random Forest's decision-making.

| Feature | Importance |
|---|---:|
| Low | 18.99% |
| Close | 16.88% |
| Open | 16.34% |
| Volume | 15.99% |
| High | 15.36% |
| Google Trends | 10.14% |
| Tweet Count | 3.03% |
| Negative Ratio | 2.08% |
| Positive Ratio | 1.18% |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ChaseSprigle/cs-460-project.git
cd cs-460-project
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it:

**Mac/Linux:**
```bash
source venv/bin/activate
```

**Windows:**
```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy scikit-learn transformers torch yfinance matplotlib
```

### 4. Prepare the Data

Place the required datasets in the project's `data/` directory.

The directory should contain:

- `Company.csv`
- `Tweet_Part_00.csv` through `Tweet_Part_18.csv`
- `Company_Tweet_Part_00.csv` through `Company_Tweet_Part_04.csv`
- `google_trends.tsv`

The program combines the split tweet datasets into `Tweet.csv` and `Company_Tweet.csv`.

The Kaggle dataset must be downloaded separately. Google Trends data must also be provided in the expected TSV format.

### 5. Run the Stock Predictor

From the project root directory:

```bash
python src/market_predictor/stock_predictor.py
```

The program processes the data, performs sentiment analysis, downloads historical stock prices, trains the Random Forest classifier, and prints evaluation results.

The FinBERT model is downloaded through Hugging Face when first loaded, so an internet connection is required.

## Future Improvements

Potential improvements include:

- Experimenting with different tweet sample sizes.
- Comparing Random Forest with other machine learning algorithms.
- Testing different Random Forest hyperparameters.
