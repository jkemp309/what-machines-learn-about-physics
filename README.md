# What are machines learning about physics?

MPhys Physics research project, University of Leeds (2026–27, ongoing).

Machine learning is now used across the sciences to predict outcomes and compress complex data. But when a network trained on one set of physical inputs accurately predicts outcomes outside that range, is it learning physics, or is it using a representation we do not immediately understand?

Rather than only asking whether a network gets the right answer, I want to look inside it and understand what information it uses. Spin models are a good place to do this, because the physics is known exactly and the network's internal features can be compared against it.

## 1. Learning the dynamics of a 1D Ising chain

A network is given a ring of 100 spins and predicts the ring one Monte Carlo sweep later. The data is 50 Metropolis runs at T = 2; the simulated energy agrees with the exact result to 0.1%.

**With a single linear layer, the learned 100 × 100 matrix is not a bit-flip operator.** It is a positive band around the diagonal: each spin's future depends on itself (+0.28) and its nearest neighbours (+0.15 each), and on nothing beyond about three sites. In other words, "a spin tends to keep its value and to align with its neighbours", which is what ferromagnetic dynamics should do over one sweep.

![Learned weight against distance](ising_chain/results/1layer_profile.png)

For heat-bath dynamics this can be checked exactly. The average new value of an updated spin is a linear function of its neighbours, so the best possible single linear layer is W = T₁ᴺ, where T₁ is the expected effect of one update attempt. Retraining on heat-bath data gives learned weights 0.420, 0.151, 0.028 for distances 0, 1, 2, against the prediction 0.422, 0.151, 0.028.

**With two layers, the output of the first layer on its own (the "effective chain") is not physically realistic when the layer is fully connected:** it has zero energy, infinite effective temperature and no correlation with the input. The reason is that only the overall input-to-output map is constrained by training. For any invertible matrix A,

    W₂W₁ = (W₂A⁻¹)(AW₁)

so the first layer can scramble the spins in any reversible way as long as the second layer unscrambles them. Nothing pushes the middle layer towards being physical unless the architecture forces it.

**An activation function on its own (tanh) does not fix this. Restricting the first layer to be local does.** When each site only sees its 5 nearest input spins, with the same weights everywhere, the effective chain follows the input's domain structure and has an effective temperature of 1.73 (true value 2.00). It also gives the lowest test error.

| First layer | Test error | Effective temperature (true: 2.00) |
|---|---|---|
| Fully connected, linear | 0.766 | ∞ |
| Fully connected, tanh | 0.774 | ∞ |
| Local, tanh | 0.764 | 1.73 |

![Input chain and the effective chain from each model](ising_chain/results/2layer_effective_chains.png)

## 2. What does a phase classifier look at?

Carrasquilla and Melko (2017) showed that a neural network can tell the ordered and disordered phases of the 2D Ising model apart directly from raw spin configurations. I trained a small version (36 spins → 3 hidden neurons → 2 classes, test accuracy about 83–85%) and looked at its first layer.

If a neuron gives roughly the same weight W̄ₖ to every spin, its pre-activation becomes

    zₖ ≈ W̄ₖ Σᵢ σᵢ + bₖ = N W̄ₖ m + bₖ

so a straight-line relationship with the magnetisation m, together with roughly uniform weights, means the neuron is acting as a magnetisation detector. In 20 of 21 training runs at least one hidden neuron did this, without ever being told about magnetisation.

![Hidden neurons against magnetisation](ising_2d/results/1_layer1_interpretability.png)

Scripts 04–07 take this towards quantum data, following the transverse-field Ising model. They also test giving the network spin-pair products σᵢσⱼ as inputs: these are unchanged under a global spin flip, so they keep track of local alignment even when the average magnetisation is zero. The "quantum" data used so far is synthetic, generated with the transition built in, so these scripts are a test of the pipeline rather than a physics result.

## Limitations

- The chain results use one temperature (T = 2), one system size (N = 100) and one random seed, so differences of order 10⁻³ in test error may not be significant.
- The effective-chain energy applies the real-spin formula to values that are not ±1, so it is a comparison measure rather than a physical energy.
- The 2D labels come from the known critical temperature, so a classification boundary near Tc is not an independent discovery of it.

## Next steps

- Repeat the chain experiments over several seeds and temperatures, and check whether the local layer's effective temperature tracks the true one.
- Force the effective chain to be made of spins, with a ±1 penalty or a hard sign activation.
- Use the same setup as an error-correction problem: a 1D chain with random flipped spins is the classical repetition code, and the pair products sᵢsᵢ₊₁ are its syndrome bits. Do a trained network's layers learn to compute them?
- Replace the synthetic quantum data with real measurement snapshots of the transverse-field Ising model.

## Running the code

```bash
pip install -r requirements.txt
```

Run the scripts in each folder in number order, from inside that folder. To use heat-bath dynamics, set `METHOD = "heatbath"` in `ising_chain/01_generate_data.py`.

The project began with a two-particle collision model using my supervisor's code, which is not included here.

## Reference

J. Carrasquilla and R. G. Melko, "Machine learning phases of matter", *Nature Physics* 13, 431 (2017).
