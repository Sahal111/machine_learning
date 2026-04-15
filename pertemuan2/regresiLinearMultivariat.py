import pandas as pd
import numpy as np

from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression

# Data c₂ontoh multivariat
data = {
    'Luas (m²)': [50, 70, 90, 110, 130],
    'Kamar': [2, 3, 3, 4, 4],
    'Jarak (km)': [10, 5, 3, 2, 1],
    'Harga (juta Rp)': [300, 420, 500, 600, 750] 
}
df =pd.DataFrame(data)

# pisahkan fitur (x) dan target (y)
X = df[['Luas (m²)', 'Kamar', 'Jarak (km)']]
Y = df['Harga (juta Rp)']

# Latih model 
model = LinearRegression()
model.fit(X, Y)

# konfesien regresi
print(f"Intercept (𝙱₀): {model.intercept_:.2f}")
print(f"Koenfisien (𝙱₁, 𝙱₂, 𝙱₃): {model.coef_}")

data_baru = pd.DataFrame([[100, 3, 4]],
                        columns=['Luas (m²)', 'Kamar', 'Jarak (km)'])

# Prediksi untuk rumah : 100m², 3 kamar, 4 km dari pusat kota
prediksi = model.predict(data_baru)
print(f"Prediksi harga: Rp {prediksi[0]:.0f} juta")

# Mean Squared Error
# Data aktual (Y) dan prediksi (Y_pred)
Y = np.array([300, 420, 500, 600, 750])
Y_pred = model.predict(X) # misal: [320, 410, 490, 610, 740]

# hitung MSE 
mse = mean_squared_error(Y, Y_pred)
print(f"MSE: {mse:.2f}")

# Root Mean Squared Error (RMSE)
rmse = np.sqrt(mse)
print(f"RMSE: {rmse:.2f}")

# Koefisien Determinasi (R2 Score)
r2 = r2_score(Y, Y_pred)
print(f"R² Score: {r2:.2f}")