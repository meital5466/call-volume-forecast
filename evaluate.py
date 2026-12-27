import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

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

plt.scatter(y_test, predictions)
plt.plot([0, 120], [0, 120], color="red")
plt.title("Predicted vs actual calls (test days)")
plt.xlabel("Actual calls")
plt.ylabel("Predicted calls")
plt.tight_layout()
plt.savefig("predicted_vs_actual.png")
plt.show()