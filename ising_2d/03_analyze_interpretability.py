"""
Looks inside the trained classifier to see what its 3 hidden neurons respond to.

Saves results/1_layer1_interpretability.png with three panels:
    A  mean predicted P(ordered) against temperature, with the exact Tc
    B  each neuron's pre-activation against magnetisation m, with a straight-line
       fit. A good linear fit means the neuron has learned to measure m,
       which it was never told about.
    C  each neuron's 36 input weights. Roughly equal weights across the lattice
       mean the neuron is summing the spins, i.e. computing m.

Input: data/ising_dataset.pt, models/ising_mlp.pt
"""

import os
import torch
import torch.nn as nn

from model import IsingMLP
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')

def analyze():
    data_dir = os.path.join(os.getcwd(), 'data')
    data_path = os.path.join(data_dir, 'ising_dataset.pt')
    
    model_dir = os.path.join(os.getcwd(), 'models')
    model_path = os.path.join(model_dir, 'ising_mlp.pt')
    
    if not os.path.exists(data_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Missing data or model checkpoint! Run scripts 01 and 02 first.")
        
    dataset = torch.load(data_path)
    X = dataset['spins']
    m = dataset['magnetizations'].numpy()
    T = dataset['temperatures'].numpy()
    Tc = dataset['Tc']
    
    checkpoint = torch.load(model_path)
    model = IsingMLP(checkpoint['input_dim'], checkpoint['hidden_dim'], checkpoint['output_dim'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    with torch.no_grad():
        out, h_pre, h_post = model(X)
        probs = torch.softmax(out, dim=1).numpy()
        h_pre = h_pre.numpy()
        
    weights_w1 = model.fc1.weight.detach().numpy() 
    
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    
    # Panel A: classification against temperature
    unique_T = np.unique(T)
    mean_prob_ferro = np.array([np.mean(probs[T == t, 0]) for t in unique_T])
    
    # P(ordered) at Tc, interpolated between the simulated temperatures
    p_tc = float(np.interp(Tc, unique_T, mean_prob_ferro))
    
    axes[0].plot(unique_T, mean_prob_ferro, 'o-', color='#1f77b4', linewidth=2.5, label=r'Learned $P(\text{Ferromagnetic})$')
    axes[0].axvline(Tc, color='red', linestyle='--', linewidth=2, label=rf'Onsager $T_c = {Tc:.3f}$')
    axes[0].axhline(p_tc, color='gray', linestyle=':', linewidth=1.8, label=rf'$P(T_c) = {p_tc:.2f}$')
    axes[0].plot(Tc, p_tc, 'ro', markersize=8, zorder=5)
    axes[0].annotate(f'$P(T_c) = {p_tc:.2f}$', 
                     xy=(Tc, p_tc), 
                     xytext=(Tc + 0.15, p_tc + 0.08),
                     arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
                     fontsize=11, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    axes[0].set_xlabel('Temperature ($T$)', fontsize=12)
    axes[0].set_ylabel('Network Output Probability', fontsize=12)
    axes[0].set_title('A. Phase Classification Boundary', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10, loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Panel B: hidden-layer pre-activation against magnetisation
    colors = ['#2ca02c', '#ff7f0e', '#9467bd']
    m_fit_line = np.linspace(m.min(), m.max(), 100)
    
    for k in range(checkpoint['hidden_dim']):
        axes[1].scatter(m, h_pre[:, k], alpha=0.25, s=12, color=colors[k])
        
        # linear fit z = slope * m + intercept
        slope, intercept = np.polyfit(m, h_pre[:, k], 1)
        z_fit = slope * m_fit_line + intercept
        
       
        sign_c = '+' if intercept >= 0 else '-'
        eq_str = f'{slope:+.2f} m {sign_c} {abs(intercept):.2f}'
        
        axes[1].plot(m_fit_line, z_fit, color=colors[k], linestyle='--', linewidth=2.5, label=rf'Neuron {k+1}: $z = {eq_str}$')
        
    axes[1].set_xlabel(r'Bulk Magnetization $m(x) = \frac{1}{N} \sum_i \sigma_i$', fontsize=12)
    axes[1].set_ylabel(r'Layer 1 Pre-Activation $z_k(x) = W_1 x + b_1$', fontsize=12)
    axes[1].set_title('B. Hidden Layer 1 vs. Order Parameter', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9.5, loc='upper left')
    axes[1].grid(True, alpha=0.3)
    
    # Panel C: first-layer weights across the 36 lattice sites, with mean and spread
    spin_indices = np.arange(1, X.shape[1] + 1)
    
    for k in range(checkpoint['hidden_dim']):
        w_vals = weights_w1[k, :]
        mean_w = np.mean(w_vals)
        std_w = np.std(w_vals)
        
        axes[2].plot(spin_indices, w_vals, 'o', color=colors[k], alpha=0.35, markersize=5)
        
        axes[2].axhline(mean_w, color=colors[k], linestyle='--', linewidth=2, 
                        label=rf'Neuron {k+1} Mean $\bar{{W}}_{{{k+1}}} = {mean_w:+.3f}$')
        
        axes[2].fill_between(spin_indices, mean_w - std_w, mean_w + std_w, color=colors[k], alpha=0.08)
        
    axes[2].axhline(0, color='black', linestyle=':', alpha=0.5)
    axes[2].set_xlabel(r'Lattice Spin Index $j \in \{1, \dots, 36\}$', fontsize=12)
    axes[2].set_ylabel(r'Weight Value $W_{1, kj}$', fontsize=12)
    axes[2].set_title('C. Spatial Weight Uniformity Across Lattice', fontsize=13, fontweight='bold')
    axes[2].legend(fontsize=9.5, loc='upper right')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    out_dir = 'results'
    os.makedirs(out_dir, exist_ok=True)
    plot_path = os.path.join(out_dir, '1_layer1_interpretability.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Analysis complete! Interpretability plot saved to {plot_path}")

if __name__ == '__main__':
    analyze()
