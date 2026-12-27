import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import math

calls = pd.read_csv("city_calls_2025.csv")
calls["date"] = pd.to_datetime(calls["date"])

daily = calls.groupby("date").size().reset_index(name="calls")
daily["weekday"] = daily["date"].dt.day_of_week
daily["month"] = daily["date"].dt.month

model = RandomForestRegressor(random_state=42)
model.fit(daily[["weekday", "month"]], daily["calls"])

next_week = pd.DataFrame({"date": pd.date_range("2026-01-04", periods=7)})
next_week["weekday"] = next_week["date"].dt.day_of_week
next_week["month"] = next_week["date"].dt.month

next_week["predicted_calls"] = model.predict(next_week[["weekday", "month"]]).round()
next_week["day"] = next_week["date"].dt.day_name()

next_week["staff_needed"] = (next_week["predicted_calls"] / 25).apply(math.ceil)
print(next_week[["date", "day", "predicted_calls","staff_needed"]])

next_week.plot(x="day", y="predicted_calls", kind="bar", legend=False)
plt.title("Forecast: calls for the week of Jan 4, 2026")
plt.ylabel("Predicted calls")
plt.tight_layout()
plt.savefig("forecast_next_week.png")
plt.show()