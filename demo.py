"""
Train a small MLP to separate two interleaving half-moons — the classic
micrograd demo — using nothing but our own Value engine.
Run with:  python3 demo.py
"""
import math
import random

from micrograd import MLP


def make_moons(n=100, noise=0.1, seed=1337):
    """Two interleaving half circles; labels are -1 and +1."""
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0:
            x1, x2, label = math.cos(t), math.sin(t), -1
        else:
            x1, x2, label = 1 - math.cos(t), 0.5 - math.sin(t), 1
        X.append([x1 + rng.gauss(0, noise), x2 + rng.gauss(0, noise)])
        y.append(label)
    return X, y


def loss_fn(model, X, y, alpha=1e-4):
    scores = [model(x) for x in X]
    # Hinge (SVM max-margin) loss: zero once a point is on the right side by margin 1.
    data_loss = sum((1 + -yi * si).relu() for yi, si in zip(y, scores)) * (1.0 / len(X))
    # L2 regularisation keeps weights small so the boundary stays smooth.
    reg_loss = alpha * sum(p * p for p in model.parameters())
    accuracy = sum((yi > 0) == (si.data > 0) for yi, si in zip(y, scores)) / len(X)
    return data_loss + reg_loss, accuracy


def plot_ascii(model, X, y, width=60, height=24):
    """Draw the learned decision boundary in the terminal."""
    xs = [p[0] for p in X]; ys = [p[1] for p in X]
    x_min, x_max = min(xs) - 0.3, max(xs) + 0.3
    y_min, y_max = min(ys) - 0.3, max(ys) + 0.3
    grid = []
    for r in range(height):
        yy = y_max - (y_max - y_min) * r / (height - 1)
        row = []
        for c in range(width):
            xx = x_min + (x_max - x_min) * c / (width - 1)
            row.append("·" if model([xx, yy]).data > 0 else " ")
        grid.append(row)
    for (px, py), label in zip(X, y):
        c = round((px - x_min) / (x_max - x_min) * (width - 1))
        r = round((y_max - py) / (y_max - y_min) * (height - 1))
        grid[r][c] = "o" if label > 0 else "x"
    print("\n".join("".join(row) for row in grid))
    print("o = class +1   x = class -1   · = region the model calls +1")


def main():
    random.seed(1337)
    X, y = make_moons()
    model = MLP(2, [16, 16, 1])
    print(model)
    print(f"number of parameters: {len(model.parameters())}\n")

    steps = 100
    for k in range(steps):
        loss, acc = loss_fn(model, X, y)
        model.zero_grad()
        loss.backward()
        lr = 1.0 - 0.9 * k / steps  # decay the learning rate as we get closer
        for p in model.parameters():
            p.data -= lr * p.grad  # gradient descent: step downhill
        if k % 10 == 0 or k == steps - 1:
            print(f"step {k:3d}  loss {loss.data:.4f}  accuracy {acc * 100:.0f}%")

    print()
    plot_ascii(model, X, y)


if __name__ == "__main__":
    main()
