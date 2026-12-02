# mini-mlp

A tiny neural network (MLP) written from scratch in NumPy, for learning how models work.
It has **371 parameters**, under a limit of 1000, and the whole thing fits in one file: [`mlp.py`](mlp.py).

```
input (2) -> hidden (16, tanh) -> hidden (16, tanh) -> output (3, softmax)
```

The network learns to sort 2D points into 3 interleaved spiral arms. A straight line can't separate them, so the network has to learn curved boundaries.

**Try it in your browser:** https://knggoldeneye.github.io/mini-mlp/ trains the same network live, so you can watch it learn and play with the settings. The page is in [`docs/index.html`](docs/index.html).

## Run it

```bash
pip install numpy
python mlp.py
```

The script prints a gradient check, a terminal plot of the model's guesses before training, the loss and accuracy as it trains, a plot of what it learned, and predictions on new points.

## Read the code in this order

1. **Data**: `make_spirals`
2. **Parameters**: `init_params`. The weights and biases are the numbers the model learns.
3. **Forward pass**: `forward`. The input goes through `z = a @ W + b`, then `tanh`, layer by layer.
4. **Loss**: `cross_entropy`. This is one number that says how wrong the model is.
5. **Backward pass**: `backward`. The chain rule works out which way to move each parameter.
6. **Update**: `sgd_step`. Each parameter takes a small step: `param -= lr * gradient`.
7. **Training loop**: `main`. It repeats steps 3–6 thousands of times.

`gradient_check` checks the hand-written calculus against a brute-force numerical estimate.

## Experiments to try

Change the constants at the top of `mlp.py` and rerun:

| Try | What you'll learn |
|---|---|
| `LAYER_SIZES = [2, 3]` (no hidden layer) | A linear model can't fit spirals. Accuracy stays around 50%. |
| `LAYER_SIZES = [2, 4, 3]` | With too little capacity, the boundaries come out rough. |
| `LEARNING_RATE = 5.0` | Too big: the loss jumps around or blows up. |
| `LEARNING_RATE = 0.01` | Too small: learning is very slow. |
| Set all weights to `0` in `init_params` | Every neuron stays identical, so the network never learns. |
| Replace `np.tanh` with ReLU `np.maximum(0, z)` | You also need to change the derivative in `backward` to `(a_prev > 0)`. |
| Break the derivative in `backward` | The gradient check catches it. |
