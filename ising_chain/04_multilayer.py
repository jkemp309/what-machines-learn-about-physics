"""
Trains three two-layer models and asks whether the first layer on its own
produces a physically realistic "effective" Ising chain.

    spins now (100) -> layer 1 (100) -> layer 2 (100) -> prediction
                       effective chain

The models differ only in layer 1:
    linear      fully connected, no activation
    tanh        fully connected, tanh (outputs between -1 and +1, like spins)
    local tanh  each site sees only its 5 nearest inputs, with the same
                weights everywhere (a 1D convolution). This builds in two
                pieces of physics: short-range interactions, and no special site.

For each model the effective chain is compared with the real one: how
spin-like its values are, its energy per spin, an effective temperature,
and its overlap with the input.

Why the fully connected layers are not physical: only the final prediction
is trained, so layer 1 can scramble the spins in any reversible way as long
as layer 2 unscrambles them (W2 W1 = (W2 A^-1)(A W1) for any invertible A).
Making layer 1 local removes most of that freedom.

Optional: PUSH_STRENGTH adds a penalty that pushes the tanh outputs towards
+-1. In test runs it made little difference.

Input:  output/ising_chains.npz (from script 1)
Output: results/2layer_*.png
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_FILE = os.path.join("output", "ising_chains.npz")
RESULTS_FOLDER = "results"

MODELS = ["linear", "tanh", "local tanh"]
KERNEL_SIZE = 5        # inputs seen by each site in "local tanh" (odd: itself + 2 each side)
PUSH_STRENGTH = 0.0    # penalty pushing tanh outputs towards +-1; 0 = off, try 0.3 or 1.0

NUM_TEST_RUNS = 10     # runs held back for testing, never trained on
EPOCHS = 60
BATCH_SIZE = 256
LEARNING_RATE = 0.001
SEED = 1

os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Load and split the data the same way as script 2.
loaded = np.load(DATA_FILE)
data = loaded["data"].astype(np.float32)
J = float(loaded["J"])
T_real = float(loaded["temperature"])
num_runs, num_snapshots, num_spins = data.shape

inputs = data[:, :-1, :]
outputs = data[:, 1:, :]
num_train_runs = num_runs - NUM_TEST_RUNS
x_train = inputs[:num_train_runs].reshape(-1, num_spins)
y_train = outputs[:num_train_runs].reshape(-1, num_spins)
x_test = inputs[num_train_runs:].reshape(-1, num_spins)
y_test = outputs[num_train_runs:].reshape(-1, num_spins)

# Measures of how physical a set of chains is. Each takes an array of shape
# (rows, 100) and returns an average over all rows.

def neighbour_product(rows):
    """Mean of h_i h_{i+1} over all neighbouring pairs on the ring."""
    return np.mean(rows * np.roll(rows, -1, axis=1))


def energy_per_spin(rows):
    """E/N = -J <h_i h_{i+1}>. Only a true energy when the values are +-1."""
    return -J * neighbour_product(rows)


def effective_temperature(rows):
    """Temperature a real chain would need for the same neighbour agreement.

    For the 1D Ising chain <s_i s_{i+1}> = tanh(J/T), so T = J / arctanh(c).
    Values are rounded to +-1 first.
    """
    c = neighbour_product(np.sign(rows))
    c = np.clip(c, -0.999999, 0.999999)    # avoid arctanh(+-1) = infinity
    if c <= 0:
        return np.inf                      # no neighbour agreement
    return J / np.arctanh(c)


def spin_likeness(rows):
    """Mean |h| and fraction with |h| > 0.9. Both equal 1 for real spins."""
    return np.mean(np.abs(rows)), np.mean(np.abs(rows) > 0.9)


def overlap_with_input(rows, x):
    """Mean of sign(h_i) x_i: 1 = same as input, -1 = all flipped, 0 = unrelated."""
    return np.mean(np.sign(rows) * x)


def push_towards_spins(h):
    """Penalty (1 - h^2)^2: zero at h = +-1, largest at h = 0."""
    return PUSH_STRENGTH * tf.reduce_mean((1.0 - tf.square(h)) ** 2)


def wrap_around(z):
    """Pad both ends of the chain with the opposite end, for periodic boundaries."""
    p = KERNEL_SIZE // 2
    return keras.ops.concatenate([z[:, -p:], z, z[:, :p]], axis=1)


def build_model(kind):
    """Two-layer model; kind sets layer 1 ("linear", "tanh" or "local tanh")."""
    penalty = push_towards_spins if (PUSH_STRENGTH > 0 and kind != "linear") else None

    inp = keras.Input(shape=(num_spins,))

    if kind == "linear":
        # fully connected, no activation
        h = keras.layers.Dense(num_spins, activation=None, name="layer1")(inp)

    elif kind == "tanh":
        # fully connected, tanh (+ optional penalty)
        h = keras.layers.Dense(num_spins, activation="tanh",
                               activity_regularizer=penalty, name="layer1")(inp)

    elif kind == "local tanh":
        # 1D convolution: the same 5 weights slide along the ring.
        z = keras.layers.Reshape((num_spins, 1))(inp)
        z = keras.layers.Lambda(wrap_around)(z)
        z = keras.layers.Conv1D(1, KERNEL_SIZE, activation="tanh",
                                activity_regularizer=penalty, name="conv")(z)
        h = keras.layers.Reshape((num_spins,), name="layer1")(z)

    else:
        raise ValueError(kind)

    # layer 2: same for every model
    out = keras.layers.Dense(num_spins, activation=None, name="layer2")(h)

    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss="mse")
    return model


def first_layer_matrix(model, kind):
    """Layer 1 as a 100 x 100 matrix W1[i, j] (input j -> effective site i).

    For the local model this is built from the 5 shared weights, giving a
    band around the diagonal and zeros elsewhere.
    """
    if kind == "local tanh":
        kernel = model.get_layer("conv").get_weights()[0].ravel()
        p = KERNEL_SIZE // 2
        W1 = np.zeros((num_spins, num_spins))
        for i in range(num_spins):
            for k in range(KERNEL_SIZE):
                # kernel position k looks at input spin i - p + k
                W1[i, (i - p + k) % num_spins] = kernel[k]
        return W1, kernel
    return model.get_layer("layer1").get_weights()[0].T, None   # transpose as in script 2


# Train each model and extract its effective chain.
results = {}
for kind in MODELS:
    print("\n=== Training the '%s' model ===" % kind)
    keras.utils.set_random_seed(SEED)     # same initial weights for each model
    model = build_model(kind)
    history = model.fit(x_train, y_train, validation_data=(x_test, y_test),
                        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

    # Test MSE without the penalty, so the three models are compared fairly.
    prediction = model.predict(x_test, verbose=0)
    test_mse = np.mean((prediction - y_test) ** 2)

    # Run the test rows through layer 1 only to get the effective chains.
    first_layer_only = keras.Model(inputs=model.inputs,
                                   outputs=model.get_layer("layer1").output)
    h = first_layer_only.predict(x_test, verbose=0)

    W1, kernel = first_layer_matrix(model, kind)
    results[kind] = dict(h=h, mse=test_mse, W1=W1)
    print("Test MSE: %.4f" % test_mse)
    if kernel is not None:
        print("The 5 shared layer-1 weights (left neighbour 2, left 1, self,"
              " right 1, right 2):", np.round(kernel, 3))

# Comparison table. The first row is the real input chains, for reference.

def table_row(name, rows, mse_text):
    size, frac = spin_likeness(rows)
    T_eff = effective_temperature(rows)
    print("%-12s %8s %8.3f %9.3f %10.3f %8.2f %9.3f"
          % (name, mse_text, size, frac, energy_per_spin(rows), T_eff,
             overlap_with_input(rows, x_test)))

print("\n%-12s %8s %8s %9s %10s %8s %9s"
      % ("Chain", "Test MSE", "Avg |h|", "|h|>0.9", "Energy/N", "T_eff", "Overlap"))
print("-" * 70)
table_row("real input", x_test, "-")
for kind in MODELS:
    table_row(kind, results[kind]["h"], "%.4f" % results[kind]["mse"])
print("\nReal temperature used to make the data: T = %.2f" % T_real)
print("Exact energy per spin at that temperature: %+.3f" % (-J * np.tanh(J / T_real)))
print("For comparison, the one-layer model in script 2 had a test MSE of"
      " about 0.765.")

# Plot 1: one input chain (red +1, blue -1) and the effective chain each model
# makes from it. A physical effective chain should show solid blocks of red
# and blue, like the input.
example = 0      # which test row to draw
fig, axes = plt.subplots(len(MODELS) + 1, 1, figsize=(7, 3.6), sharex=True)
strips = [("real input", x_test[example])] + \
         [(k + " layer 1", results[k]["h"][example]) for k in MODELS]
for ax, (name, row) in zip(axes, strips):
    limit = max(1.0, np.max(np.abs(row)))
    ax.imshow(row[np.newaxis, :], cmap="RdBu_r", vmin=-limit, vmax=limit,
              aspect="auto")
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
axes[-1].set_xlabel("Spin position")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, "2layer_effective_chains.png"), dpi=150)
plt.close()

# Plot 2: histograms of effective-chain values. Real spins would give two
# spikes, at -1 and +1.
fig, axes = plt.subplots(1, len(MODELS), figsize=(9, 2.8))
for ax, kind in zip(axes, MODELS):
    ax.hist(results[kind]["h"].ravel(), bins=80, color="tab:blue")
    ax.set_title(kind, fontsize=9)
    ax.set_xlabel("Value in effective chain")
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, "2layer_histograms.png"), dpi=150)
plt.close()

# Plot 3: layer 1 weight matrices. The fully connected models look like noise
# (the scrambling freedom described at the top); the local model has a band
# by construction, so the interest is in its values.
fig, axes = plt.subplots(1, len(MODELS), figsize=(10, 3.4))
for ax, kind in zip(axes, MODELS):
    W1 = results[kind]["W1"]
    limit = np.max(np.abs(W1))
    ax.imshow(W1, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_title(kind + " (layer 1)", fontsize=9)
    ax.set_xlabel("Input spin j")
axes[0].set_ylabel("Effective-chain site i")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, "2layer_W1_matrices.png"), dpi=150)
plt.close()

print("Pictures saved in the '%s' folder." % RESULTS_FOLDER)
