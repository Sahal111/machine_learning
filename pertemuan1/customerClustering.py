from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np

# data contoh: penghasilan vs pengeluaran pelanggan (dalam juta Rp)
x = np.array([
    [3, 2], [4, 3], [10, 8],
    [15, 12], [20, 18], [30, 25]
])

# gunakan K-Means dengan 2 cluster
KMeans = KMeans(n_clusters=2)
KMeans.fit(x)
labels = KMeans.predict(x)

# vvisualisasi
plt.scatter(x[:, 0], x[:, 1], c=labels, cmap='viridis')
plt.xlabel("Penghasilan")
plt.ylabel("pengeluaran")
plt.title("Clustering Pelanggan")
plt.show()