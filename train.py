import torch.optim as optim

model = TCCT()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

X_tensor = torch.tensor(X_scaled, dtype=torch.float32)          # (num_samples, T, features)
y_tensor = torch.tensor(X_scaled, dtype=torch.float32)          # 自回归预测示例

for epoch in range(100):
    optimizer.zero_grad()
    output = model(X_tensor)
    loss = criterion(output, y_tensor)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")