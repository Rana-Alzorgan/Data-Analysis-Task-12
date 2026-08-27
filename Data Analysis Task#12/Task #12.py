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

# %% Create (Year , Month , Day of Week) new columns

daily_sales['date'] = pd.to_datetime(daily_sales['date'])
daily_sales['date'].dtype
daily_sales['year'] = daily_sales['date'].dt.year
daily_sales['month'] = daily_sales['date'].dt.month
daily_sales['day_of_week'] = daily_sales['date'].dt.day_of_week

#%% Set date Column as Dataframe index

daily_sales = daily_sales.set_index('date')
daily_sales.loc['2023-11']


#==================================================================
# Part # 1
#==================================================================
#%% Daily Sales
plt.figure(figsize=(14,5))
sns.lineplot(data=daily_sales,x='date',y='sales')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Daily sales')
plt.show()
#تذبذب عالي يصعب رؤية الاتجاه الحقيقي بالعين

#%% Flights Data 
flights = sns.load_dataset('flights')
flights['date'] = pd.to_datetime(flights['year'].astype(str)+ '-' + flights['month'].astype(str),format='%Y-%b')

flights = flights.set_index('date')
last_3_years = flights[flights.index.year >= flights.index.year.max() - 2]
print(last_3_years)
#%%
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
sns.lineplot(data=flights,x=flights.index,y='passengers',ax=axes[0])
axes[0].set_title('Number of Passengers Over Time')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Passengers')

sns.lineplot(data=last_3_years,x=last_3_years.index,y='passengers',ax=axes[1])
axes[1].set_title('Monthly Passengers - Last 3 Years')
axes[1].set_xlabel('Date')
axes[1].set_ylabel('Passengers')
plt.tight_layout()
plt.show()

#لرسم الاحترافي يساعد صانع القرار على فهم الاتجاهات والأنماط بسرعة، بدون الحاجة إلى تحليل كل رقم بشكل منفصل
#العناوين وأسماء المحاور والحجم المناسب وتقسيم البيانات بوضوح تجعل المعلومات أسهل في القراءة وتساعد على اتخاذ قرارات مبنية على البيانات

#==================================================================
# Part # 2
#==================================================================
#%%
daily_sales['Moving-Average'] = daily_sales['sales'].rolling(window=7).mean()
print(daily_sales)

plt.figure(figsize=(14,5))
sns.lineplot(data=daily_sales,x='date',y='sales',color = 'blue',label='Raw Sales')
sns.lineplot(data=daily_sales,x='date',y='Moving-Average',color = 'red',label='Moving Average Sales')
plt.title('Daily Sales vs 7-Day Moving Average')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.show()

# البيانات الخام (Raw Sales) بتكون متذبذبة كثير , بتطلع وتنزل من يوم لليوم، لذلك الاتجاه العام والموسمية ممكن يكونوا صعبين بالملاحظة
# المتوسط المتحرك بيكون خطه أنعم لأنه بقلل تأثير التذبذب اليومي، وبالتالي بيساعدنا نشوف الاتجاه العام والموسمية بشكل أوضح
# المتوسط المتحرك اظهرت الموسمية في شهري نوفمبر و ديسمبر بشكل اكبر

#%%
daily_sales['Moving-Average-3 days'] = daily_sales['sales'].rolling(window=3).mean()
daily_sales['Moving-Average-30 day'] = daily_sales['sales'].rolling(window=30).mean()

plt.figure(figsize=(14,5))
sns.lineplot(data=daily_sales,x='date',y='Moving-Average-3 days',color = 'blue',label='3 Days Moving Avg. Sales')
sns.lineplot(data=daily_sales,x='date',y='Moving-Average-30 day',color = 'red',label='30 Day Moving Avg. Sales')
plt.title('3 days vs 30-Day Moving Average')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.show()

# كلما كبرت نافذة المتوسط المتحرك، زادت نعومة الخط وأصبح الاتجاه العام أوضح، لكن الاستجابة للتغيرات الحديثة أصبحت أبطأ
# أما النافذة الصغيرة فتكون أقرب للبيانات الخام وتستجيب للتغيرات بسرعة أكبر، لكنها أقل نعومة

#%%
flights['Moving-Average'] = flights['passengers'].rolling(window=3).mean()


plt.figure(figsize=(14,5))
sns.lineplot(data=flights,x='date',y='passengers',color = 'blue',label='Original passengers')
sns.lineplot(data=flights,x='date',y='Moving-Average',color = 'red',label='Moving Average passengers Data')
plt.title('Monthly Passengers vs 3-Months Moving Average')
plt.xlabel('Date')
plt.ylabel('Passengers')
plt.show()

# الخط الأزرق هو البيانات الأصلية وفيه صعود وهبوط شهري واضح
# الخط الأحمر هو 3-Month Moving Average،  أنعم لأنه يحسب متوسط كل 3 أشهر متتالية، وبالتالي يساعدنا نشوف الاتجاه العام بدل التركيز على التذبذب الشهري
# مثلاً أول قيمة للـ3-Month MA بتظهر عند الشهر الثالث، لأنها تحتاج بيانات 3 أشهر حتى تحسب المتوسط

#==================================================================
# Part # 3
#==================================================================

#%%
flights = flights.sort_values("date")

#%% تقسيم البيانات
known = flights.iloc[:-12].copy()
holdout = flights.iloc[-12:].copy()

#%% Naive Forecast

#1- اخر قيمة معروفة
last_value = known["passengers"].iloc[-1]

#2- نفس اليمة لكل ال 12 شهر
holdout["naive_forecast"] = last_value


#%% Moving Average Forecast
#1- متوسط آخر 3 أشهر من البيانات المعروفة
moving_average = known["passengers"].iloc[-3:].mean()

#2- نفس المتوسط لكل الـ 12 شهر
holdout["moving_average_forecast"] = moving_average

# %% MAE

naive_mae = (abs(holdout["passengers"] - holdout["naive_forecast"])).mean()
moving_average_mae = (abs(holdout["passengers"] - holdout["moving_average_forecast"])).mean()

#%%

print("Last known value:", last_value)
print("3-month moving average:", moving_average)
print("Naive MAE:", naive_mae)
print("Moving Average MAE:", moving_average_mae)
print(holdout[["passengers", "naive_forecast", "moving_average_forecast"]])

# Moving Average MAE 85.1  >  Naive MAE 76.0 
#Naive Forecast قد يكون غير مناسب للبيانات التي تحتوي على اتجاه تصاعدي واضح، لأنه يستخدم آخر قيمة معروفة كتوقع لجميع الفترات المستقبلية ولا يلتقط الاتجاه التصاعدي. وبالمثل، فإن Moving Average قد يعاني من التأخر (Lag) لأنه يعتمد على قيم تاريخية.
#في هذا الاختبار تحديدًا، كان Naive Forecast أفضل من Moving Average، لأن قيمة MAE الخاصة به كانت أقل (76.0 مقابل 85.1). لذلك، لا نختار النموذج بناءً على افتراض مسبق، بل نقارن أداء النماذج باستخدام مقياس مثل MAE ونختار النموذج صاحب الخطأ الأقل.
