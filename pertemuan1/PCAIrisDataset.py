from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# load dataset Iris (4 fitur -> direduksi jadi 2D)
data = load_iris()
x = data.data

# reduksi dimensi dengan PCA 
pca = PCA(n_components=2)
x_pca = pca.fit_transform(x)

#Visualisasi
plt.scatter(x_pca[:, 0], x_pca[:, 1], c=data.target)
plt.xlabel("Pricipal Component 1")
plt.ylabel("Pricipal Component 2")
plt.title("PCA pada Iris Dataset")
plt.show()