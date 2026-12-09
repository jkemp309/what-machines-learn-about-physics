"""
Trains a classifier that sees nearest-neighbour products s_i s_j as well as
the raw spins, on the classical and synthetic TFIM data together.

Input features (72): the 36 spins, plus for each site the average of its
products with the neighbour to the right and the neighbour below on a 6 x 6
grid. For the TFIM data the 36 spins are really a 1D chain, so the "below"
neighbour is not a physical neighbour there.

The accuracies printed are on the training data (there is no test split here),
so they overstate how well the model generalises.

Input:  data/ising_dataset.pt, data/quantum_ising_dataset.pt
Output: results/3_correlator_network.png
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')

SEED = 0

class CorrelatorFeatureMLP(nn.Module):
    """72 features (spins + neighbour products) -> 4 tanh neurons -> 2 classes."""
    def __init__(self, num_spins=36, hidden_dim=4, output_dim=2):
        super(CorrelatorFeatureMLP, self).__init__()
        self.num_spins = num_spins
      
        input_dim = num_spins + num_spins 
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.Tanh()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
    def extract_correlator_features(self, x):
        # x has shape (batch, 36); treat it as a periodic 6 x 6 grid.
        L = int(np.sqrt(self.num_spins))
        x_grid = x.view(-1, L, L)
        
        nn_right = x_grid * torch.roll(x_grid, shifts=-1, dims=2)
        nn_down  = x_grid * torch.roll(x_grid, shifts=-1, dims=1)
        
        # average of the right and down products at each site
        correlators = (nn_right + nn_down).view(-1, self.num_spins) / 2.0
        
        features = torch.cat([x, correlators], dim=1)
        return features

    def forward(self, x):
        feat = self.extract_correlator_features(x)
        h = self.fc1(feat)
        a = self.activation(h)
        out = self.fc2(a)
        return out, h, a, feat

def run_correlator_model():
    torch.manual_seed(SEED)
    data_dir = './data'
    classical_path = os.path.join(data_dir, 'ising_dataset.pt')
    quantum_path = os.path.join(data_dir, 'quantum_ising_dataset.pt')
    
    if not os.path.exists(classical_path) or not os.path.exists(quantum_path):
        raise FileNotFoundError("Missing datasets! Run 01_generate_data.py and 04_generate_quantum_data.py first.")
        
    classical_data = torch.load(classical_path, weights_only=False)
    quantum_data = torch.load(quantum_path, weights_only=False)
    
    X_c = classical_data['spins']
    y_c = classical_data['labels']
    T_c = classical_data['temperatures'].numpy()
    Tc_exact = classical_data['Tc']
    
    X_q = quantum_data['spins']
    y_q = quantum_data['labels']
    Bx_q = quantum_data['bx_fields'].numpy()
    Bc_exact = quantum_data['Bc']
    
    num_spins = X_c.shape[1]
    model = CorrelatorFeatureMLP(num_spins=num_spins, hidden_dim=4, output_dim=2)
    
    X_train = torch.cat([X_c, X_q], dim=0)
    y_train = torch.cat([y_c, y_q], dim=0)
    
    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    
    print("Training the correlator model on classical and synthetic TFIM data...")
    model.train()
    for epoch in range(30):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            out, _, _, _ = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        out_c, h_c, a_c, feat_c = model(X_c)
        probs_c = torch.softmax(out_c, dim=1).numpy()
        
        out_q, h_q, a_q, feat_q = model(X_q)
        probs_q = torch.softmax(out_q, dim=1).numpy()
        h_q_pre = h_q.numpy()

    # mean neighbour product for each TFIM snapshot, used in panel C
    nn_correlator_q = feat_q[:, num_spins:].mean(dim=1).numpy()

    print("\n--- Correlator model (accuracy on training data) ---")
    preds_c = torch.argmax(out_c, dim=1)
    acc_c = 100.0 * (preds_c == y_c).sum().item() / y_c.size(0)
    
    preds_q = torch.argmax(out_q, dim=1)
    acc_q = 100.0 * (preds_q == y_q).sum().item() / y_q.size(0)
    
    print(f"Accuracy on classical Ising data: {acc_c:.2f}%")
    print(f"Accuracy on synthetic TFIM data: {acc_q:.2f}%")
    print("---------------------------------------------------\n")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: classical data, classification against temperature
    unique_T = np.unique(T_c)
    mean_prob_c = [np.mean(probs_c[T_c == t, 0]) for t in unique_T]
    axes[0].plot(unique_T, mean_prob_c, 'o-', color='#1f77b4', linewidth=2.5, label=r'Learned $P(\text{Ferro})$')
    axes[0].axvline(Tc_exact, color='red', linestyle='--', linewidth=2, label=rf'Onsager $T_c = {Tc_exact:.3f}$')
    axes[0].set_xlabel('Temperature ($T$)', fontsize=12)
    axes[0].set_ylabel('Network Output Probability', fontsize=12)
    axes[0].set_title('A. Classical Ising data', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Panel B: TFIM data, classification against field
    unique_Bx = np.unique(Bx_q)
    mean_prob_q = [np.mean(probs_q[Bx_q == b, 0]) for b in unique_Bx]
    p_at_bc = np.interp(Bc_exact, unique_Bx, mean_prob_q)
    
    axes[1].plot(unique_Bx, mean_prob_q, 's-', color='#2ca02c', linewidth=2.5, label=r'Learned $P(\text{Quantum Ferro})$')
    axes[1].axvline(Bc_exact, color='black', linestyle='--', linewidth=2, label=rf'Quantum Critical $B_{{x,c}} = {Bc_exact:.1f}$')
    axes[1].axhline(p_at_bc, color='gray', linestyle=':', linewidth=1.5)
    axes[1].plot(Bc_exact, p_at_bc, 'ro', markersize=8)
    axes[1].text(Bc_exact + 0.08, p_at_bc + 0.05, f'P(B_c) = {p_at_bc:.2f}', fontsize=11, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='green', alpha=0.9))
    axes[1].set_xlabel(r'Transverse Magnetic Field ($B_x$)', fontsize=12)
    axes[1].set_ylabel('Network Output Probability', fontsize=12)
    axes[1].set_title('B. Synthetic TFIM data', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # Panel C: hidden-layer pre-activation against mean neighbour product
    colors = ['#2ca02c', '#ff7f0e', '#9467bd', '#d62728']
    for k in range(h_q_pre.shape[1]):
        axes[2].scatter(nn_correlator_q, h_q_pre[:, k], alpha=0.3, s=12, color=colors[k])
        slope, intercept = np.polyfit(nn_correlator_q, h_q_pre[:, k], 1)
        x_trend = np.linspace(np.min(nn_correlator_q), np.max(nn_correlator_q), 100)
        y_trend = slope * x_trend + intercept
        sign_str = '+' if intercept >= 0 else '-'
        axes[2].plot(x_trend, y_trend, color=colors[k], linewidth=2.5,
                     label=f'Neuron {k+1}: z_{k+1} = {slope:+.2f} C_{{2nd}} {sign_str} {abs(intercept):.2f}')

    axes[2].set_xlabel(r'2nd-Order Spin Correlator $C_{2nd} = \frac{1}{N} \sum_{\langle ij \rangle} \sigma_i \sigma_j$', fontsize=12)
    axes[2].set_ylabel(r'Layer 1 Pre-Activation $z_k(x)$', fontsize=12)
    axes[2].set_title('C. Hidden layer against neighbour product', fontsize=13, fontweight='bold')
    axes[2].legend(fontsize=9, loc='upper left')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    plot_path = 'results/3_correlator_network.png'
    os.makedirs('results', exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Plot saved to {plot_path}")

if __name__ == '__main__':
    run_correlator_model()
