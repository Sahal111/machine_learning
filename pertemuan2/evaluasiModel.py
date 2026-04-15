import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# data
x = np.array([50, 70, 90, 110, 130]).reshape(-1, 1)
y = np.array([300, 420, 500, 600, 750])

# Train model
model = LinearRegression()
model.fit(x, y)
y_pred = model.predict(x)

# Evaluasi
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")