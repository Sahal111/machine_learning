from sklearn.linear_model import LinearRegression
import numpy as np

# Data Ccontoh: luas rumah (m²) vs harga (juta Rp)
x = np.array([[50], [70], [90]]) # fitur
y = np.array([300, 420, 500]) # label

# Latih Model regresi linear
model = LinearRegression()
model.fit(x, y)

# Prediksi harga rumah 80 m²
prediksi = model.predict(np.array([[80]]))
print(f"Prediksi harga: Rp {prediksi[0]:.0f} juta")