#%% Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px


#%% 
np.random.seed(42)
dates = pd.date_range(start='2023-01-01', end='2024-12-31', freq='D')
sales = np.random.randint(500, 2000, size=len(dates)) + np.where(pd.Series(dates).dt.month.isin([11, 12]), 800, 0)
daily_sales = pd.DataFrame({'date': dates, 'sales': sales})

#%% 
# 1- ترتيب البيانات
daily_sales = daily_sales.sort_values("date")

# التأكد أن التاريخ datetime
daily_sales["date"] = pd.to_datetime(daily_sales["date"])


#%% Resampling إلى مستوى شهري

monthly_sales = (daily_sales.set_index("date")["sales"].resample("ME").sum())

print(monthly_sales)


#%% رسم البيانات الشهرية

plt.figure(figsize=(12, 5))

plt.plot(monthly_sales.index,monthly_sales.values,marker="o",label="Monthly Sales")

plt.title("Monthly Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

plt.show()


#%% Moving Average - 3 أشهر

monthly_ma = monthly_sales.rolling(3).mean()

plt.figure(figsize=(12, 5))

plt.plot(monthly_sales.index,monthly_sales.values,marker="o",label="Actual Sales")

plt.plot(monthly_ma.index,monthly_ma.values,linewidth=2,label="3-Month Moving Average")

plt.title("Monthly Sales with 3-Month Moving Average")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

plt.show()


#%% تقسيم البيانات

known = monthly_sales.iloc[:-2].copy()

holdout = monthly_sales.iloc[-2:].copy()


#%% Moving Average Forecast

# متوسط آخر 3 أشهر من البيانات المعروفة
moving_average = known.iloc[-3:].mean()

# نفس المتوسط للشهرين المخفيين
forecast = pd.Series(moving_average,index=holdout.index)


#%% مقارنة Actual مع Forecast

comparison = pd.DataFrame({"Actual": holdout,"Forecast": forecast})

comparison["Absolute_Error"] = (comparison["Actual"] - comparison["Forecast"]).abs()

print(comparison)


#%% MAE

mae = comparison["Absolute_Error"].mean()

print(f"MAE = {mae:.2f}")


#%% Forecast vs Actual

plt.figure(figsize=(12, 5))

plt.plot(known.index,known.values,label="Known Data")

plt.plot(holdout.index,holdout.values,marker="o",label="Actual Holdout")

plt.plot(forecast.index,forecast.values,marker="o",linestyle="--",label="Moving Average Forecast")

plt.title("Moving Average Forecast vs Actual")
plt.xlabel("Date")
plt.legend()

plt.show()

