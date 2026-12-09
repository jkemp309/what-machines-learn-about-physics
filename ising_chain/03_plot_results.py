"""
Plots what the one-layer model from script 2 learned, and compares it with
the exact answer.

Question: is W just a bit-flip operator, or does it learn the real local
update rule?

Saves to results/:
    1layer_loss.png     training and test loss per epoch
    1layer_matrix.png   the 100 x 100 weight matrix W
    1layer_profile.png  average weight against distance between spins,
                        with the exact heat-bath prediction
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures without opening a window
import matplotlib.pyplot as plt

MODEL_FILE = os.path.join("output", "model_1layer.npz")
RESULTS_FOLDER = "results"
os.makedirs(RESULTS_FOLDER, exist_ok=True)


loaded = np.load(MODEL_FILE)
W = loaded["W"]         # W[i, j]: effect of spin j now on spin i one sweep later
biases = loaded["biases"]
train_loss = loaded["train_loss"]
test_loss = loaded["test_loss"]
J = float(loaded["J"])
T = float(loaded["temperature"])
method = str(loaded["method"])
steps_between = int(loaded["steps_between"])
N = W.shape[0]


# Plot 1: loss curves. If the test loss stays close to the training loss, the
# model has learned a rule rather than memorising its training data.
plt.figure(figsize=(4.5, 3.5))
epochs = np.arange(1, len(train_loss) + 1)
plt.plot(epochs, train_loss, label="Training rows")
plt.plot(epochs, test_loss, label="Hidden test rows")
plt.xlabel("Epoch")
plt.ylabel("Loss (mean squared error)")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, "1layer_loss.png"), dpi=150)
plt.close()


# Plot 2: the weight matrix (red positive, blue negative, white zero).
# A bit-flip operator would be -1 on the diagonal and 0 everywhere else.
# A local update rule instead shows a positive diagonal (a spin depends on
# itself) with weaker bands beside it (its neighbours). The corners are not
# an error: spins 0 and 99 are neighbours on the ring.
limit = np.max(np.abs(W))
plt.figure(figsize=(5.0, 4.2))
plt.imshow(W, cmap="RdBu_r", vmin=-limit, vmax=limit)
plt.colorbar(label="Weight")
plt.xlabel("Input spin j (now)")
plt.ylabel("Output spin i (later)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, "1layer_matrix.png"), dpi=150)
plt.close()


# Plot 3: weight against distance. No site on a ring is special, so every row
# of W should be the same pattern shifted along. Averaging over rows gives
#     profile[d] = mean over i of W[i, i + d]
# where d = 0 is the spin itself and d = +-1 its nearest neighbours.
max_distance = 8
distances = np.arange(-max_distance, max_distance + 1)
profile = np.zeros(len(distances))
spread = np.zeros(len(distances))
for k, d in enumerate(distances):
    values = W[np.arange(N), (np.arange(N) + d) % N]
    profile[k] = np.mean(values)
    spread[k] = np.std(values)      # variation between rows

plt.figure(figsize=(4.8, 3.6))
plt.errorbar(distances, profile, yerr=spread, fmt="o", capsize=3,
             label="Learned weights (mean and spread over rows)")

# Exact prediction for heat-bath dynamics.
# A heat-bath update sets a spin's expected value to (gamma/2)(s_left + s_right),
# with gamma = tanh(2J/T). This is linear, so one layer with no activation can
# represent it exactly. One update attempt picks a random spin, so on average
#     T1 = (1 - 1/N) I + (gamma / 2N) A,    A = nearest-neighbour matrix
# and one sweep of N attempts is T1^N. The best one-layer model should learn
# W = T1^N. For Metropolis data this is only approximate.
gamma = np.tanh(2.0 * J / T)
neighbours = np.zeros((N, N))
for i in range(N):
    neighbours[i, (i - 1) % N] = 1.0
    neighbours[i, (i + 1) % N] = 1.0
T1 = (1.0 - 1.0 / N) * np.eye(N) + (gamma / (2.0 * N)) * neighbours
predicted = np.linalg.matrix_power(T1, steps_between)
predicted_profile = [predicted[0, d % N] for d in distances]
label = "Heat-bath prediction"
if method != "heatbath":
    label += " (data used %s,\nso only a rough guide)" % method
plt.plot(distances, predicted_profile, "x--", color="gray", label=label)

plt.axhline(0.0, color="black", linewidth=0.5)
plt.xlabel("Distance d between input and output spin")
plt.ylabel("Average weight W[i, i+d]")
plt.ylim(top=1.45 * max(np.max(profile), np.max(predicted_profile)))   # leave room for the legend
plt.legend(frameon=False, fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, "1layer_profile.png"), dpi=150)
plt.close()


# Print the numbers to quote.
centre = max_distance   # index of d = 0
print("Data made with: %s updates, T = %.2f, %d attempts between snapshots"
      % (method, T, steps_between))
print("Average weight on the spin itself (d = 0):      %+.3f" % profile[centre])
print("Average weight on nearest neighbours (d = +-1): %+.3f"
      % np.mean([profile[centre - 1], profile[centre + 1]]))
print("Average weight on next-nearest (d = +-2):       %+.3f"
      % np.mean([profile[centre - 2], profile[centre + 2]]))
print("Average weight far away (|d| > %d):              %+.3f"
      % (max_distance, np.mean([W[i, (i + d) % N] for i in range(N)
                                 for d in range(max_distance + 1, N - max_distance)])))
print("Biggest bias (should be close to 0):            %.3f" % np.max(np.abs(biases)))
print("Pictures saved in the '%s' folder." % RESULTS_FOLDER)
