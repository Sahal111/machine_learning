import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Data contoh: luas tanah (x) vs harga rumah (y)
x = np.array([50, 70, 90, 110, 130]).reshape(-1, 1) # fitur (dalam m²)
y = np.array([300, 420, 500, 600, 750,])            # Target (dalam juta Rp)

# latih model regresi linear
model = LinearRegression()
model.fit(x, y)

# prediksi harga untuk luas 100 m²
prediksi = model.predict(np.array([[1100]]))
print(f"Prediksi harga untuk 100 m²: Rp {prediksi[0]:.0f} juta")

# visualisasi
plt.scatter(x, y, color='blue', label='Data Asli')
plt.plot(x, model.predict(x), color='red', label='Garis Regresi')
plt.xlabel('Luas Tanah (m²)')
plt.ylabel('Harga Rumah (juta Rp)')
plt.legend()
plt.show()
