import pandas as pd

calls = pd.read_csv("city_calls_2025.csv")
calls["date"] = pd.to_datetime(calls["date"])

daily = calls.groupby("date").size().reset_index(name="calls")

daily["weekday"] = daily["date"].dt.day_of_week
daily["month"] = daily["date"].dt.month

print(daily.head(10))
print("Days:", len(daily))
