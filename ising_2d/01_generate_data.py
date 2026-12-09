"""
Generates 6 x 6 snapshots of the 2D Ising model with Metropolis Monte Carlo,
at 26 temperatures from T = 1.0 to 3.5 (100 snapshots each).

Each snapshot is labelled ordered (T < Tc) or disordered (T > Tc), using the
exact critical temperature. The network is given these labels, so it does not
find the transition itself.

Output: data/ising_dataset.pt (spins, magnetisation, temperature, label)
"""

import os
import numpy as np
import torch

SEED = 0


def metropolis_sweep(spins, beta, rng):
    """One sweep: attempt a Metropolis flip at every site in turn."""
    L = spins.shape[0]
    for i in range(L):
        for j in range(L):
            s = spins[i, j]
            nb = spins[(i+1)%L, j] + spins[(i-1)%L, j] + spins[i, (j+1)%L] + spins[i, (j-1)%L]
            dE = 2.0 * s * nb
            if dE <= 0 or rng.random() < np.exp(-dE * beta):
                spins[i, j] = -s


def generate_ising_2d(L=6, n_samples_per_temp=100, temps=None):
    """Simulate each temperature and save the labelled snapshots."""
    if temps is None:
        temps = np.linspace(1.0, 3.5, 26)
    
    rng = np.random.default_rng(SEED)
    N = L * L
    samples = []
    magnetizations = []
    temperatures = []
    labels = []
    
    Tc = 2.269185   # exact critical temperature (Onsager)
    
    print(f"Generating Ising data for L={L} (N={N} spins) across {len(temps)} temperatures...")
    
    for T in temps:
        beta = 1.0 / T
        spins = rng.choice([-1, 1], size=(L, L))   # random start
        
        for _ in range(300):                        # thermalise
            metropolis_sweep(spins, beta, rng)
        
        for _ in range(n_samples_per_temp):
            for _ in range(5):   # sweeps between saved snapshots, to reduce correlation
                metropolis_sweep(spins, beta, rng)
            
            flat_spins = spins.flatten().copy()
            mag = np.mean(flat_spins)
            label = 0 if T < Tc else 1   # 0 = ordered, 1 = disordered
            
            samples.append(flat_spins)
            magnetizations.append(mag)
            temperatures.append(T)
            labels.append(label)
            
    dataset = {
        'spins': torch.tensor(np.array(samples), dtype=torch.float32),
        'magnetizations': torch.tensor(np.array(magnetizations), dtype=torch.float32),
        'temperatures': torch.tensor(np.array(temperatures), dtype=torch.float32),
        'labels': torch.tensor(np.array(labels), dtype=torch.long),
        'L': L,
        'Tc': Tc
    }
    
    data_dir = os.path.join(os.getcwd(), 'data')
    os.makedirs(data_dir, exist_ok=True)
    save_path = os.path.join(data_dir, 'ising_dataset.pt')
    torch.save(dataset, save_path)
    print(f"Data generation complete! Saved {len(samples)} samples to {save_path}")

if __name__ == '__main__':
    generate_ising_2d()
