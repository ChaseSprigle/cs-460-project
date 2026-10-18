import os
import serpapi  
import pandas as pd
from dotenv import load_dotenv


load_dotenv()
#initializes the API client with the API key and stocks
api_key = os.getenv('SERPAPI_KEY')
stocks = ["Apple", "Google", "Microsoft", "Amazon", "Tesla"]

dataframes = []

client = serpapi.Client(api_key=api_key)

for stock in stocks:
    params = {
        "engine": "google_trends",
        "q": stock,
        "data_type": "TIMESERIES",
        "geo": "US",
        "date": "2015-01-01 2020-12-31"
    }

    #get data from the API and handle potential errors
    try:
        results = client.search(params)
        interest_over_time = results.get("interest_over_time", {})
        timeline_data = interest_over_time.get("timeline_data", [])

        rows = []
        #process each item in the timeline data
        for item in timeline_data:
            values_list = item.get("values", [])

            #gets the interest value, defaulting to 0 if the list is empty or not a list
            if isinstance(values_list, list) and len(values_list) > 0:
                first_value_dict = values_list[0]
                interest_value = first_value_dict.get("extracted_value", 0)
            else:
                interest_value = 0

            #append the processed data to the rows list
            rows.append({
                "date": item.get("date"), 
                "stock": stock,
                "interest": interest_value
            })

        #create a DataFrame from the rows and add it to the list of DataFrames
        stock_dataframe = pd.DataFrame(rows)
        dataframes.append(stock_dataframe)
        print(f"Successfully processed: {stock}")

    #handle any exceptions that occur during the API call or data processing
    except Exception as e:
        print(f"Error occurred while fetching data for {stock}: {e}")

#combine all the DataFrames into a single DataFrame and save it to a CSV file
if dataframes:
    final_dataframe = pd.concat(dataframes, ignore_index=True)
    final_dataframe.to_csv("stock_trends.csv", index=False)
    print("\nData successfully saved to stock_trends.csv.")
else:
    print("\nNo data was fetched.")




    