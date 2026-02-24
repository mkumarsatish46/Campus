import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_excel("campus_energy.xlsx")

df['timestamp'] = pd.to_datetime(df['timestamp'])

daily_energy = df.groupby('timestamp')['energy_kWh'].sum().reset_index()

daily_energy['day'] = daily_energy['timestamp'].dt.day
daily_energy['month'] = daily_energy['timestamp'].dt.month
daily_energy['weekday'] = daily_energy['timestamp'].dt.weekday
daily_energy['is_weekend'] = daily_energy['weekday'].apply(lambda x: 1 if x >= 5 else 0)

X = daily_energy[['day','month','weekday','is_weekend']]
y = daily_energy['energy_kWh']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("energy_model.pkl", "wb"))

print("Model trained and saved successfully.")
