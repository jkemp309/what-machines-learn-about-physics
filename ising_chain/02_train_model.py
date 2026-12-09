"""
Trains the simplest possible neural network to predict how the spin chain
changes over one sweep.

The network is a single layer with no activation function:

    prediction = W x spins_now + b

Because it is this simple, the 100 x 100 weight matrix W can be read
directly: W[i, j] is how much spin j now affects the prediction for spin i
one sweep later. Script 3 plots W to see what rule the network learned.

Input:  output/ising_chains.npz (from script 1)
Output: output/model_1layer.npz (weights, biases and loss curves)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

DATA_FILE = os.path.join("output", "ising_chains.npz")
OUTPUT_FILE = os.path.join("output", "model_1layer.npz")

NUM_TEST_RUNS = 10     # runs held back for testing, never trained on
EPOCHS = 60            # passes through the training data
BATCH_SIZE = 256
LEARNING_RATE = 0.001
SEED = 1


loaded = np.load(DATA_FILE)
data = loaded["data"].astype(np.float32)   # shape (runs, snapshots, spins)
num_runs, num_snapshots, num_spins = data.shape
print("Loaded data with shape", data.shape)

# Each training example is a pair: snapshot t (input) and snapshot t+1 (target).
inputs = data[:, :-1, :]
outputs = data[:, 1:, :]

# Split by whole runs, not random snapshots. Snapshots from the same run are
# similar to each other, so a random split would let the test set leak into
# training.
num_train_runs = num_runs - NUM_TEST_RUNS
x_train = inputs[:num_train_runs].reshape(-1, num_spins)
y_train = outputs[:num_train_runs].reshape(-1, num_spins)
x_test = inputs[num_train_runs:].reshape(-1, num_spins)
y_test = outputs[num_train_runs:].reshape(-1, num_spins)
print("Training examples: %d, test examples: %d" % (len(x_train), len(x_test)))


keras.utils.set_random_seed(SEED)

# One fully connected layer, no activation: prediction = W x spins_now + b.
model = keras.Sequential([
    keras.Input(shape=(num_spins,)),
    keras.layers.Dense(num_spins, activation=None, name="layer1"),
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="mse",
)
model.summary()   # 10,100 parameters: 100 x 100 weights + 100 biases

# The test runs are only used to track the loss after each epoch, never to train.
history = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2,
)


# Compare against two simple baselines. Predicting 0 for every spin gives a
# loss of exactly 1, and "nothing changes" (output = input) is the other.
# The loss can never reach 0: the dynamics are random, so even the exact rule
# can only predict the average next state.
test_loss = model.evaluate(x_test, y_test, verbose=0)
print("\nTest loss of the trained model:        %.4f" % test_loss)
print("Test loss if you always predict 0:     %.4f" % np.mean(y_test ** 2))
print("Test loss if you predict 'no change':  %.4f" % np.mean((y_test - x_test) ** 2))

# Keras stores weights as [input, output]; transpose so that W[i, j] is the
# effect of spin j now on spin i later.
kernel, biases = model.get_layer("layer1").get_weights()
W = kernel.T

np.savez(
    OUTPUT_FILE,
    W=W,
    biases=biases,
    train_loss=np.array(history.history["loss"]),
    test_loss=np.array(history.history["val_loss"]),
    J=loaded["J"],
    temperature=loaded["temperature"],
    method=loaded["method"],
    steps_between=loaded["steps_between"],
)
print("Saved weights, biases and loss curves to", OUTPUT_FILE)
