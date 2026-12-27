import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

calls = pd.read_csv("city_calls_2025.csv")
calls["date"] = pd.to_datetime(calls["date"])

daily = calls.groupby("date").size().reset_index(name="calls")
daily["weekday"] = daily["date"].dt.day_of_week
daily["month"] = daily["date"].dt.month

X = daily[["weekday", "month"]]
y = daily["calls"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)
print("Average error:", round(error, 1), "calls per day")

new_day = pd.DataFrame({"weekday": [5], "month": [8]})
print("Prediction for a Saturday in August:", round(model.predict(new_day)[0]))