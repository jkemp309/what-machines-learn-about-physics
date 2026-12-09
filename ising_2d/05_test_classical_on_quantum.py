"""
Tests the classifier trained on classical 2D Ising data (script 02) on the
synthetic TFIM snapshots (script 04), without retraining.

Note: the 36 TFIM spins are a 1D chain, but the classifier treats them as the
same 36 inputs it saw for the 6 x 6 lattice. Since its neurons mainly measure
magnetisation, which ignores spin positions, this still works.

Input:  models/ising_mlp.pt, data/quantum_ising_dataset.pt
Output: data/classical_on_quantum_results.pt
"""

import os
import torch
import torch.nn as nn

from model import IsingMLP
import numpy as np

def evaluate_classical_model_on_quantum_data():
    
    data_path = './data/quantum_ising_dataset.pt'
        
    model_path = './models/ising_mlp.pt'
        
    if not os.path.exists(data_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Missing quantum dataset or trained classical model! Run 01-04 scripts first.")
        
    print(f"Loading quantum dataset from: {data_path}")
    print(f"Loading classical model checkpoint from: {model_path}")
    
    quantum_dataset = torch.load(data_path, weights_only=False)
    X_q = quantum_dataset['spins']
    y_q = quantum_dataset['labels']
    Bx = quantum_dataset['bx_fields'].numpy()
    m_q = quantum_dataset['magnetizations'].numpy()
    Bc = quantum_dataset['Bc']
    
    checkpoint = torch.load(model_path, weights_only=False)
    model = IsingMLP(checkpoint['input_dim'], checkpoint['hidden_dim'], checkpoint['output_dim'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Run the classical model on the TFIM data.
    with torch.no_grad():
        out, h_pre, h_post = model(X_q)
        probs = torch.softmax(out, dim=1).numpy()
        preds = torch.argmax(out, dim=1)
        h_pre = h_pre.numpy()
        
    correct = (preds == y_q).sum().item()
    total = y_q.size(0)
    accuracy = 100.0 * correct / total
    
    print("\n--- Classical model tested on synthetic TFIM data ---")
    print(f"Accuracy: {accuracy:.2f}%")
    print("------------------------------------------------------\n")
    
    results = {
        'probabilities': probs,
        'predictions': preds.numpy(),
        'h_preactivations': h_pre,
        'bx_fields': Bx,
        'magnetizations': m_q,
        'true_labels': y_q.numpy(),
        'Bc': Bc,
        'accuracy': accuracy
    }
    
    out_dir = './data'
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, 'classical_on_quantum_results.pt')
    torch.save(results, save_path)
    print(f"Saved quantum test evaluation results to {save_path}")

if __name__ == '__main__':
    evaluate_classical_model_on_quantum_data()
