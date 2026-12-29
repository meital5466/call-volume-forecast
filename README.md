# Call Volume Forecast 🤖📞

A machine learning model that **predicts how many calls a municipal call center will get each day**, and turns the forecast into a **staffing recommendation**.

Built with Python, Pandas, scikit-learn and Matplotlib.

> This is the follow-up to my [City Call Center Analysis](https://github.com/meital5466/city-call-center-analysis) project. It uses the same **simulated dataset** of ~24,000 calls in 2025 (real call-level data from Israeli call centers is not public).

---

## The Problem

A call-center manager has to decide every week **how many people to put on each shift**. Too few, and residents wait. Too many, and money is wasted. If we can predict the number of calls, we can plan staff ahead of time.

## How It Works

1. **Prepare the data** (`prepare.py`): turn 24,000 individual calls into a table of 365 days, with the number of calls each day.
2. **Features**: the model gets two pieces of information about each day:
   - `weekday`: day of the week (0 = Monday … 6 = Sunday)
   - `month`: 1–12
3. **Target**: `calls`, the number of calls that day.
4. **Train and test** (`train.py`): the days are split into 80% for training and 20% for testing. The model is a **Random Forest Regressor**.

---

## Results

| Approach | Average error (calls per day) |
|---|---|
| Simple guess: always predict the yearly average | ~20 |
| **My Random Forest model** | **~8** |

The model's error is about **2.5 times smaller** than a simple guess. A normal day has about 67 calls.

### Predicted vs. actual (test days)

Each dot is one test day. Dots close to the red line are accurate predictions.

![Predicted vs actual](predicted_vs_actual.png)

What I learned from this chart:
- The model clearly found **two types of days**: weekends (about 20–50 calls) and weekdays (about 60–100 calls).
- On the **busiest days** (105–120 calls) the model predicts too low (~93). It only knows the weekday and month, so it cannot know about a storm, a holiday or a city event.

---

## Forecast and Staffing Recommendation

`forecast.py` trains the model on the full year and predicts the week of **January 4, 2026**. Assuming one employee can handle about 25 calls a day, it also calculates how many employees are needed (always rounding **up**, so no calls are left unanswered):

| Day | Predicted calls | Staff needed |
|---|---|---|
| Sunday | 98 | 4 |
| Monday | 82 | 4 |
| Tuesday | 79 | 4 |
| Wednesday | 74 | 3 |
| Thursday | 67 | 3 |
| Friday | 50 | 2 |
| Saturday | 30 | 2 |

![Forecast for next week](forecast_next_week.png)

---

## Limitations and Next Steps

- **Add weather data:** rain brings many more water-related calls in winter.
- **Add holidays and special events:** these change call volume and the model doesn't know about them yet.
- **Forecast by hour, not only by day**, so shifts can be planned more precisely.
- **Connect the forecast to a shift-scheduling app**, so the staffing recommendation is created automatically each week.

---

## Project Files

| File | What it does |
|---|---|
| `city_calls_2025.csv` | The dataset (simulated) |
| `prepare.py` | Builds the daily table and features |
| `train.py` | Trains and tests the model, prints the average error |
| `evaluate.py` | Chart: predicted vs. actual calls |
| `forecast.py` | Forecast for next week + staff needed |

## How to Run

```bash
pip install -r requirements.txt
python train.py
python forecast.py
```

---

## About Me

I'm **Meital**. I manage a municipal security operations center (חמ\"ל) and build management and scheduling systems for businesses and local councils. I have a background in criminology and law enforcement. I'm studying Python, Data Analysis, Machine Learning and AI. This project comes from a real question I deal with at work: how many people do we need on each shift?
