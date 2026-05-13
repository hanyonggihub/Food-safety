from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import dtw

# 聚类数量 K
K = 3

# DTW-KMeans 聚类
model = TimeSeriesKMeans(n_clusters=K, metric="dtw", max_iter=10, random_state=42)
labels = model.fit_predict(X_scaled)

# 查看聚类结果
print("Cluster labels:", labels)

# 权重示例
weights = np.array([0.4, 0.4, 0.2])  # moisture, fatty_acid, mold_count
quality_index = np.tensordot(X_scaled, weights, axes=(2, 0))

# 对每个聚类求平均作为质量评价
cluster_quality = []
for k in range(K):
    cluster_quality.append(quality_index[labels==k].mean())

print("Cluster quality indices:", cluster_quality)