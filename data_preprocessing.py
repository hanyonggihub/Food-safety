import numpy as np
from sklearn.preprocessing import StandardScaler

# 假设 X.shape = (num_samples, num_timesteps, num_features)
# num_features = 3 -> moisture, fatty_acid, mold_count
X = np.load("rapeseed_data.npy")

# 标准化
scalers = [StandardScaler() for _ in range(X.shape[2])]
X_scaled = np.zeros_like(X)
for i in range(X.shape[2]):
    X_scaled[:, :, i] = scalers[i].fit_transform(X[:, :, i])