import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

df = pd.read_excel("fraud_dataset.xlsx")

X = df.drop("target", axis=1).values
y = df["target"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x

model = FraudNet()
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 3000

for epoch in range(epochs):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 400 == 0:
        print(f"Epoch {epoch+1}, Loss = {loss.item()}")

with torch.no_grad():
    preds = (model(X) > 0.5).float()
    acc = (preds.eq(y)).sum() / len(y)
    print(f"\nModel Acc: {acc.item()*100}%")


new_tx = torch.tensor([[3500, 2, 20, 1, 3]], dtype=torch.float32)
new_tx = torch.tensor(scaler.transform(new_tx), dtype=torch.float32)

with torch.no_grad():
    prob = model(new_tx).item()
    print(f"\nFraud prob: {prob}")
