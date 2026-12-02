"""
mini-mlp: a tiny neural network (Multi-Layer Perceptron) written from scratch.

Only dependency: NumPy (for arrays and matrix multiplication).
No PyTorch, no TensorFlow, no magic. Every step a "real" framework does for
you is written out by hand here, so you can read it and see how it works.

THE TASK
--------
We generate 2D points arranged in 3 interleaved spiral arms. Each point
(x, y) belongs to one arm: class 0, 1 or 2. The network must learn to look
at (x, y) and say which arm it's on. A straight line can't separate the arms,
so the network has to learn a curved boundary. That's what hidden layers are for.

THE MODEL
---------
    input (2)  ->  hidden layer 1 (16)  ->  hidden layer 2 (16)  ->  output (3)
       x, y          tanh                     tanh                     softmax

Parameter count:
    layer 1: 2*16  weights + 16 biases =  48
    layer 2: 16*16 weights + 16 biases = 272
    layer 3: 16*3  weights +  3 biases =  51
                                  total = 371   (limit: 1000)

Run it:
    python mlp.py
"""

import numpy as np

# Fixed seed so you get the same result every run. Change it to experiment.
rng = np.random.default_rng(seed=0)

# ---------------------------------------------------------------------------
# Hyperparameters: the knobs YOU choose (the model doesn't learn these).
# Try changing them and watch what happens!
# ---------------------------------------------------------------------------
LAYER_SIZES = [2, 16, 16, 3]   # input, hidden..., output
LEARNING_RATE = 0.5            # how big a step to take downhill each update
EPOCHS = 3000                  # how many times to go over the whole dataset
MAX_PARAMS = 1000


# ===========================================================================
# 1. DATA
# ===========================================================================
def make_spirals(points_per_class=100, num_classes=3, noise=0.2):
    """Create the spiral dataset.

    Returns:
        X: shape (N, 2)  -- the (x, y) coordinates
        y: shape (N,)    -- the class label (0, 1, 2) for each point
    """
    X, y = [], []
    for c in range(num_classes):
        r = np.linspace(0.0, 1.0, points_per_class)                 # radius grows outward
        t = np.linspace(c * 4, (c + 1) * 4, points_per_class)       # angle; each class offset
        t = t + rng.normal(0, noise, points_per_class)              # a bit of noise
        X.append(np.column_stack([r * np.sin(t), r * np.cos(t)]))
        y.append(np.full(points_per_class, c))
    return np.vstack(X), np.concatenate(y)


# ===========================================================================
# 2. PARAMETERS (the numbers the model learns)
# ===========================================================================
def init_params(layer_sizes):
    """Create a weight matrix W and bias vector b for each layer.

    W has shape (inputs, outputs). Each column is one neuron; each neuron
    computes a weighted sum of all its inputs plus its own bias.

    We start weights as small random numbers. If they were all zero, every
    neuron would compute the same thing and get the same update forever
    (they'd never become different). Randomness "breaks the symmetry".
    Scaling by 1/sqrt(inputs) ("Xavier" init) keeps signals from blowing up
    or shrinking to nothing as they pass through layers.
    """
    params = []
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.normal(0, 1, (n_in, n_out)) / np.sqrt(n_in)
        b = np.zeros(n_out)
        params.append([W, b])
    return params


def count_params(params):
    return sum(W.size + b.size for W, b in params)


# ===========================================================================
# 3. FORWARD PASS: input -> prediction
# ===========================================================================
def softmax(z):
    """Turn raw scores ("logits") into probabilities that sum to 1.

    Subtracting the max first doesn't change the answer, but stops exp()
    from overflowing on big numbers.
    """
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    """Run inputs through the network.

    For each layer:   z = a @ W + b     (linear: weighted sum)
                      a = tanh(z)       (non-linear "activation")
    The last layer uses softmax instead of tanh to produce probabilities.

    Why the non-linearity? Without it, stacking layers is pointless: a linear
    function of a linear function is still just linear, i.e. a straight line.
    tanh lets the network bend and fold space to fit curves.

    We return a "cache" of every intermediate activation because the
    backward pass needs them to compute gradients.
    """
    a = X
    cache = [a]
    for i, (W, b) in enumerate(params):
        z = a @ W + b
        is_last = i == len(params) - 1
        a = softmax(z) if is_last else np.tanh(z)
        cache.append(a)
    return a, cache   # a = probabilities, shape (N, num_classes)


# ===========================================================================
# 4. LOSS: how wrong are we? (one number; lower is better)
# ===========================================================================
def cross_entropy(probs, y):
    """Average of -log(probability the model gave to the CORRECT class).

    If the model says 100% for the right answer: -log(1) = 0   (perfect)
    If it says 1% for the right answer:        -log(0.01) = 4.6 (bad)
    Guessing randomly among 3 classes gives -log(1/3) ≈ 1.10, so that's
    roughly where training starts.
    """
    n = len(y)
    correct_class_probs = probs[np.arange(n), y]
    return -np.mean(np.log(correct_class_probs + 1e-12))


# ===========================================================================
# 5. BACKWARD PASS (backpropagation): which way should each param move?
# ===========================================================================
def backward(params, cache, y):
    """Compute the gradient of the loss with respect to every W and b.

    A gradient tells us: "if I nudge this parameter up a tiny bit, how much
    does the loss go up?" We then move each parameter the OPPOSITE way.

    We use the chain rule, going from the output back to the input, which
    is why it's called BACKpropagation. Notation: dX means d(loss)/dX.
    """
    n = len(y)
    grads = [None] * len(params)

    # --- Output layer -------------------------------------------------------
    # A famously neat result: for softmax + cross-entropy together, the
    # gradient w.r.t. the logits z is simply (probs - one_hot(y)) / n.
    # i.e. "how much you over-predicted each class".
    probs = cache[-1]
    dz = probs.copy()
    dz[np.arange(n), y] -= 1
    dz /= n

    # --- Walk backwards through the layers ----------------------------------
    for i in reversed(range(len(params))):
        W, b = params[i]
        a_prev = cache[i]           # the input this layer received

        # z = a_prev @ W + b, so:
        dW = a_prev.T @ dz          # each weight's gradient = input * output-gradient
        db = dz.sum(axis=0)         # bias is added to every sample, so sum over samples
        grads[i] = [dW, db]

        if i > 0:
            da_prev = dz @ W.T      # send the gradient back to the previous layer
            # previous layer did a = tanh(z); derivative of tanh is 1 - tanh^2
            dz = da_prev * (1 - a_prev ** 2)

    return grads


# ===========================================================================
# 6. UPDATE: gradient descent
# ===========================================================================
def sgd_step(params, grads, lr):
    """Take one small step downhill: param = param - lr * gradient."""
    for (W, b), (dW, db) in zip(params, grads):
        W -= lr * dW
        b -= lr * db


# ===========================================================================
# Extra: verify backprop is correct with a numerical gradient check
# ===========================================================================
def gradient_check(params, X, y, eps=1e-5, samples=5):
    """Compare our hand-written gradients with brute force estimates.

    Numerical gradient: nudge a param by +eps and -eps, measure the loss,
    and compute (loss_plus - loss_minus) / (2 * eps). Slow, but obviously
    correct. If it matches backward(), our calculus is right.
    """
    _, cache = forward(params, X)
    grads = backward(params, cache, y)
    worst = 0.0
    for layer, (W, _b) in enumerate(params):
        for _ in range(samples):
            i, j = rng.integers(W.shape[0]), rng.integers(W.shape[1])
            old = W[i, j]
            W[i, j] = old + eps
            loss_plus = cross_entropy(forward(params, X)[0], y)
            W[i, j] = old - eps
            loss_minus = cross_entropy(forward(params, X)[0], y)
            W[i, j] = old
            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[layer][0][i, j]
            rel_err = abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic))
            worst = max(worst, rel_err)
    return worst


# ===========================================================================
# Extra: draw what the model learned, right in your terminal
# ===========================================================================
def ascii_plot(params, X, y, width=60, height=26):
    """Shade each cell of a grid by the class the model predicts there
    (. : -), and overlay the real training points (0 1 2)."""
    shades = ".:-"
    xs = np.linspace(-1.1, 1.1, width)
    ys = np.linspace(1.1, -1.1, height)
    grid = np.array([[gx, gy] for gy in ys for gx in xs])
    pred = forward(params, grid)[0].argmax(axis=1).reshape(height, width)
    canvas = [[shades[p] for p in row] for row in pred]
    for (px, py), label in zip(X, y):
        col = int(round((px + 1.1) / 2.2 * (width - 1)))
        row = int(round((1.1 - py) / 2.2 * (height - 1)))
        canvas[row][col] = str(label)
    print("\n".join("".join(row) for row in canvas))


# ===========================================================================
# MAIN: put it all together
# ===========================================================================
def main():
    X, y = make_spirals()
    params = init_params(LAYER_SIZES)

    n_params = count_params(params)
    assert n_params <= MAX_PARAMS, f"{n_params} params is over the {MAX_PARAMS} limit!"
    print(f"Network: {' -> '.join(map(str, LAYER_SIZES))}   ({n_params} parameters)")
    print(f"Dataset: {len(X)} points, {len(set(y))} classes\n")

    err = gradient_check(params, X, y)
    print(f"Gradient check: worst relative error = {err:.2e}  "
          f"({'OK, backprop is correct' if err < 1e-5 else 'PROBLEM!'})\n")

    print("Before training (random weights), the model's guesses look like:")
    ascii_plot(params, X, y)
    print()

    # The training loop: forward -> loss -> backward -> update. Repeat.
    # (This is "full-batch" gradient descent: every step uses all points.
    #  Real models usually use small random "mini-batches" instead.)
    for epoch in range(EPOCHS + 1):
        probs, cache = forward(params, X)
        loss = cross_entropy(probs, y)
        grads = backward(params, cache, y)
        sgd_step(params, grads, LEARNING_RATE)

        if epoch % 300 == 0:
            acc = np.mean(probs.argmax(axis=1) == y)
            print(f"epoch {epoch:5d}   loss {loss:.4f}   accuracy {acc:6.1%}")

    print("\nAfter training, the learned decision regions:")
    ascii_plot(params, X, y)

    # Use the trained model on brand-new points
    print("\nPredictions on new points:")
    for point in [(0.0, 0.0), (0.5, 0.5), (-0.6, 0.2), (0.3, -0.7)]:
        p = forward(params, np.array([point]))[0][0]
        print(f"  {point!s:>12} -> class {p.argmax()}   probabilities {np.round(p, 3)}")


if __name__ == "__main__":
    main()
