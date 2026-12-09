"""
Simulates a 1D Ising chain of 100 spins with periodic boundary conditions
(a 1D Ising ring) using single-spin Monte Carlo (Metropolis or heat-bath),
and saves snapshots one sweep apart.

Output: output/ising_chains.npz, used by scripts 2 and 4.
"""

import os
import numpy as np

NUM_SPINS = 100
NUM_RUNS = 50                        # independent runs, each from a random start
NUM_SNAPSHOTS = 500                  # snapshots saved per run

J = 1.0                              # ferromagnetic coupling (units of J, k_B = 1)
TEMPERATURE = 2.0                    # no phase transition in 1D for T > 0
METHOD = "metropolis"                # "metropolis" or "heatbath"

STEPS_BETWEEN_SNAPSHOTS = NUM_SPINS  # one sweep between snapshots
WARMUP_SWEEPS = 100                  # discarded for thermalisation
SEED = 12345

OUTPUT_FOLDER = "output"
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "ising_chains.npz")


def chain_energy(spins):
    """E = -J * sum_i s_i s_{i+1}, with periodic boundaries."""
    return -J * np.sum(spins * np.roll(spins, -1))


def update_one_spin(spins, rng):
    """Pick one random spin and update it in place."""
    i = rng.integers(NUM_SPINS)
    neighbour_sum = spins[(i - 1) % NUM_SPINS] + spins[(i + 1) % NUM_SPINS]

    if METHOD == "metropolis":
        # Flip with probability min(1, exp(-dE/T)).
        delta_E = 2.0 * J * spins[i] * neighbour_sum
        if delta_E <= 0.0 or rng.random() < np.exp(-delta_E / TEMPERATURE):
            spins[i] = -spins[i]

    elif METHOD == "heatbath":
        # Redraw the spin from its conditional distribution given its neighbours.
        prob_up = 1.0 / (1.0 + np.exp(-2.0 * J * neighbour_sum / TEMPERATURE))
        spins[i] = 1 if rng.random() < prob_up else -1

    else:
        raise ValueError("METHOD must be 'metropolis' or 'heatbath'")


rng = np.random.default_rng(SEED)
data = np.zeros((NUM_RUNS, NUM_SNAPSHOTS, NUM_SPINS), dtype=np.int8)  # [run, snapshot, site]

for run in range(NUM_RUNS):
    spins = rng.choice([-1, 1], size=NUM_SPINS)

    for _ in range(WARMUP_SWEEPS * NUM_SPINS):
        update_one_spin(spins, rng)

    for snap in range(NUM_SNAPSHOTS):
        data[run, snap] = spins
        for _ in range(STEPS_BETWEEN_SNAPSHOTS):
            update_one_spin(spins, rng)

    print("Run %2d of %d done. Energy per spin of last row: %+.3f"
          % (run + 1, NUM_RUNS, chain_energy(data[run, -1]) / NUM_SPINS))

# Check against the exact 1D result, E/N = -J tanh(J/T).
measured = np.mean([chain_energy(row) for run in data for row in run]) / NUM_SPINS
exact = -J * np.tanh(J / TEMPERATURE)
print("\nAverage energy per spin: measured %+.4f, exact %+.4f" % (measured, exact))

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
np.savez_compressed(
    OUTPUT_FILE,
    data=data,
    J=J,
    temperature=TEMPERATURE,
    method=METHOD,
    steps_between=STEPS_BETWEEN_SNAPSHOTS,
)
print("Saved %d runs x %d snapshots x %d spins to %s"
      % (NUM_RUNS, NUM_SNAPSHOTS, NUM_SPINS, OUTPUT_FILE))
