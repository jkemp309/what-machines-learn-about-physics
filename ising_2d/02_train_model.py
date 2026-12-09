"""
Trains a small classifier to label 2D Ising snapshots as ordered or disordered.

Network: 36 spins -> 3 tanh neurons -> 2 classes (see model.py). The hidden
layer is kept to 3 neurons so each one can be inspected in script 03.
Data is split 80/20 into training and test sets at random.

Input:  data/ising_dataset.pt (from script 01)
Output: models/ising_mlp.pt
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split

from model import IsingMLP

SEED = 0


def train():
    torch.manual_seed(SEED)
    data_dir = os.path.join(os.getcwd(), 'data')
    data_path = os.path.join(data_dir, 'ising_dataset.pt')
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}! Run 01_generate_data.py first.")
        
    dataset_dict = torch.load(data_path)
    X = dataset_dict['spins']
    y = dataset_dict['labels']
    
    # Note: snapshots at the same temperature are only 5 sweeps apart, so a random
    # split is not fully independent. Splitting by temperature would be stricter.
    dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    
    input_dim = X.shape[1]
    model = IsingMLP(input_dim=input_dim, hidden_dim=3, output_dim=2)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    
    print("Training PyTorch Ising Classifier...")
    model.train()
    for epoch in range(25):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            out, _, _ = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            
    # Test accuracy on the held-out 20%.
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            out, _, _ = model(batch_x)
            preds = torch.argmax(out, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
            
    accuracy = 100.0 * correct / total
    print(f"Training Complete! Test Accuracy: {accuracy:.2f}%")
    
    model_dir = os.path.join(os.getcwd(), 'models')
    os.makedirs(model_dir, exist_ok=True)
    checkpoint_path = os.path.join(model_dir, 'ising_mlp.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_dim': input_dim,
        'hidden_dim': 3,
        'output_dim': 2,
        'accuracy': accuracy
    }, checkpoint_path)
    print(f"Saved trained model checkpoint to {checkpoint_path}")

if __name__ == '__main__':
    train()
