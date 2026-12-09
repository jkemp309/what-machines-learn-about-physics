"""
Generates synthetic "measurement-like" snapshots that mimic the 1D
transverse-field Ising model (TFIM), H = -J sum Z_i Z_{i+1} - B_x sum X_i,
at 26 field values from B_x = 0 to 2.5.

This is NOT a quantum simulation. Each snapshot is 36 independent random
spins whose average matches the exact TFIM magnetisation
    m_z = (1 - B_x^2)^(1/8)   for B_x < 1,   0 otherwise,
plus a simple rule that copies some spins to their neighbour to add short-range
correlation. The transition at B_x = 1 is therefore built in. The data is
used to test the pipeline (scripts 05-07), not to learn real quantum physics.

Output: data/quantum_ising_dataset.pt
"""

import os
import numpy as np
import torch

SEED = 0

def generate_quantum_tfim_data(N=36, n_samples_per_field=100, bx_fields=None):
    """Generate the synthetic snapshots and save them."""
    if bx_fields is None:
        bx_fields = np.linspace(0.0, 2.5, 26)
        
    rng = np.random.default_rng(SEED)
    Bc = 1.0   # exact critical field of the 1D TFIM (J = 1)
    
    samples = []
    magnetizations = []
    field_values = []
    labels = []
    
    print(f"Generating synthetic TFIM-like snapshots for N={N} spins across {len(bx_fields)} field values...")
    
    for Bx in bx_fields:
        # exact TFIM magnetisation
        if Bx < Bc:
            mag_order = (1.0 - Bx**2)**(1/8)
        else:
            mag_order = 0.0
            
        for _ in range(n_samples_per_field):
            # pick the +m or -m branch at random
            sector = rng.choice([-1, 1])
            mean_mag = sector * mag_order
            
            # probability of +1 so that the average spin is mean_mag
            p_up = 0.5 * (1.0 + mean_mag)
            p_up = np.clip(p_up, 0.001, 0.999)
            
            # draw 36 independent spins
            spins = rng.choice([1, -1], size=N, p=[p_up, 1.0 - p_up])
            
            # ad hoc short-range correlation: copy a spin to its right
            # neighbour, more often at small field
            if Bx > 0 and Bx < 2.0:
                corr_strength = max(0.0, 1.0 - Bx / 2.0) * 0.3
                for i in range(N - 1):
                    if rng.random() < corr_strength:
                        spins[i+1] = spins[i]
            
            actual_mag = np.mean(spins)
            label = 0 if Bx < Bc else 1   # 0 = ordered, 1 = disordered
            
            samples.append(spins)
            magnetizations.append(actual_mag)
            field_values.append(Bx)
            labels.append(label)
            
    dataset = {
        'spins': torch.tensor(np.array(samples), dtype=torch.float32),
        'magnetizations': torch.tensor(np.array(magnetizations), dtype=torch.float32),
        'bx_fields': torch.tensor(np.array(field_values), dtype=torch.float32),
        'labels': torch.tensor(np.array(labels), dtype=torch.long),
        'N': N,
        'Bc': Bc
    }
    
    
    data_dir = './data'
    os.makedirs(data_dir, exist_ok=True)
    
    save_path = os.path.join(data_dir, 'quantum_ising_dataset.pt')
    torch.save(dataset, save_path)
    print(f"Quantum data generation complete! Saved {len(samples)} samples to {save_path}")

if __name__ == '__main__':
    generate_quantum_tfim_data()
