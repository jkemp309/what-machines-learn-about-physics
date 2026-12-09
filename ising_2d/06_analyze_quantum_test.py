"""
Plots how the classical classifier responds to the synthetic TFIM data.

Saves results/2_classical_network_on_quantum_data.png:
    A  mean P(ordered) against field B_x, with B_c = 1
    B  hidden-neuron pre-activations against magnetisation m_z
    C  spread of m_z between snapshots at each field

Input: data/classical_on_quantum_results.pt (from script 05)
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')

def analyze_quantum_test():
    results_path = './data/classical_on_quantum_results.pt'
        
    if not os.path.exists(results_path):
        raise FileNotFoundError("Missing evaluation results! Run script 05 (05_test_classical_on_quantum.py) first.")
        
    results = torch.load(results_path, weights_only=False)
    probs = results['probabilities']
    h_pre = results['h_preactivations']
    Bx = results['bx_fields']
    m_q = results['magnetizations']
    Bc = results['Bc']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
   
    # Panel A: classification against field
    unique_Bx = np.unique(Bx)
    mean_prob_ferro = [np.mean(probs[Bx == b, 0]) for b in unique_Bx]
    
    # P(ordered) at B_c, interpolated between the simulated fields
    p_at_bc = np.interp(Bc, unique_Bx, mean_prob_ferro)
    
    axes[0].plot(unique_Bx, mean_prob_ferro, 'o-', color='#d62728', linewidth=2.5, label=r'Classical Model $P(\text{Ferromagnetic})$')
    axes[0].axvline(Bc, color='black', linestyle='--', linewidth=2, label=rf'Quantum Critical Field $B_{{x,c}} = {Bc:.1f}$')
    axes[0].axhline(p_at_bc, color='gray', linestyle=':', linewidth=1.5)
    axes[0].plot(Bc, p_at_bc, 'ro', markersize=8)
    axes[0].text(Bc + 0.08, p_at_bc - 0.08, f'P(B_c) = {p_at_bc:.2f}', fontsize=11, fontweight='bold', 
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='red', alpha=0.9))
    
    axes[0].set_xlabel(r'Transverse Magnetic Field ($B_x$)', fontsize=12)
    axes[0].set_ylabel('Classical Network Output Probability', fontsize=12)
    axes[0].set_title('A. Classical model on synthetic TFIM data', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
   
    # Panel B: hidden-layer pre-activation against magnetisation
   
    colors = ['#2ca02c', '#ff7f0e', '#9467bd']
    num_neurons = h_pre.shape[1]
    
    for k in range(num_neurons):
        axes[1].scatter(m_q, h_pre[:, k], alpha=0.3, s=12, color=colors[k])
        
        # linear fit
        slope, intercept = np.polyfit(m_q, h_pre[:, k], 1)
        x_trend = np.linspace(np.min(m_q), np.max(m_q), 100)
        y_trend = slope * x_trend + intercept
        
        sign_str = '+' if intercept >= 0 else '-'
        axes[1].plot(x_trend, y_trend, color=colors[k], linewidth=2.5, 
                     label=f'Neuron {k+1}: z_{k+1} = {slope:+.2f}m_z {sign_str} {abs(intercept):.2f}')
                     
    axes[1].set_xlabel(r'Quantum $Z$-Basis Magnetization $m_z(\vec{\sigma})$', fontsize=12)
    axes[1].set_ylabel(r'Layer 1 Pre-Activation $z_k(\vec{\sigma}) = W_1 x + b_1$', fontsize=12)
    axes[1].set_title('B. Hidden layer against magnetisation', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9, loc='upper left')
    axes[1].grid(True, alpha=0.3)
    
    
    # Panel C: magnetisation spread at each field
   
    mag_std_per_bx = [np.std(m_q[Bx == b]) for b in unique_Bx]
    
    axes[2].plot(unique_Bx, mag_std_per_bx, 's-', color='#9467bd', linewidth=2.5, label=r'Spread of magnetisation $\sigma(m_z)$')
    axes[2].axvline(Bc, color='black', linestyle='--', linewidth=2, label=rf'$B_{{x,c}} = {Bc:.1f}$')
    axes[2].set_xlabel(r'Transverse Magnetic Field ($B_x$)', fontsize=12)
    axes[2].set_ylabel(r'Magnetization Fluctuation $\sigma(m_z)$', fontsize=12)
    axes[2].set_title('C. Magnetisation spread between snapshots', fontsize=13, fontweight='bold')
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = 'results/2_classical_network_on_quantum_data.png'
    os.makedirs('results', exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Analysis complete! Plot saved to {plot_path}")

if __name__ == '__main__':
    analyze_quantum_test()
