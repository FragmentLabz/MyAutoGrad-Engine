"""
Checks the engine's gradients against finite differences:
nudge each input by a tiny h and see how much the output moves.
Run with:  python3 -m unittest -v
"""
import math
import unittest

from micrograd import MLP, Value


def numerical_grads(f, xs, h=1e-6):
    """Approximate df/dx_i for plain floats via central differences."""
    grads = []
    for i in range(len(xs)):
        up = list(xs); up[i] += h
        dn = list(xs); dn[i] -= h
        grads.append((f(*up) - f(*dn)) / (2 * h))
    return grads


def check(test, f, xs):
    vals = [Value(x) for x in xs]
    out = f(*vals)
    out.backward()
    plain_f = lambda *a: f(*[Value(x) for x in a]).data
    for v, g in zip(vals, numerical_grads(plain_f, xs)):
        test.assertAlmostEqual(v.grad, g, places=4)


class TestEngine(unittest.TestCase):
    def test_lecture_example(self):
        # The hand-worked example from the first lecture.
        a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
        e = a * b
        d = e + c
        L = d * f
        L.backward()
        self.assertEqual(L.data, -8.0)
        self.assertEqual(a.grad, 6.0)
        self.assertEqual(b.grad, -4.0)
        self.assertEqual(c.grad, -2.0)
        self.assertEqual(f.grad, 4.0)

    def test_reused_variable_accumulates(self):
        # b = a + a  ->  db/da = 2. This only works because grads use +=, not =.
        a = Value(3.0)
        b = a + a
        b.backward()
        self.assertEqual(a.grad, 2.0)

    def test_neuron_tanh(self):
        def f(x1, x2, w1, w2, b):
            return (x1 * w1 + x2 * w2 + b).tanh()
        check(self, f, [2.0, 0.0, -3.0, 1.0, 6.8813735870195432])

    def test_tanh_from_exp_matches_tanh(self):
        # Building tanh out of exp and division should give the same gradient.
        x1, x2 = Value(0.7), Value(0.7)
        x1.tanh().backward()
        e = (2 * x2).exp()
        ((e - 1) / (e + 1)).backward()
        self.assertAlmostEqual(x1.grad, x2.grad, places=10)

    def test_mixed_ops(self):
        def f(a, b):
            c = a + b
            d = a * b + b ** 3
            c = c + c + 1
            c = c + 1 + c + (-a)
            d = d + d * 2 + (b + a).relu()
            d = d + 3 * d + (b - a).relu()
            e = c - d
            g = e ** 2 / 2.0
            g = g + 10.0 / g
            return g + (a.exp() / 10).log() - 1 / b
        check(self, f, [-4.0, 2.0])

    def test_mlp_backward_matches_numeric(self):
        import random
        random.seed(0)
        net = MLP(3, [4, 4, 1])
        x = [2.0, 3.0, -1.0]
        loss = (net(x) - 1.0) ** 2
        net.zero_grad()
        loss.backward()
        # spot-check a few weights by nudging them directly
        h = 1e-6
        for p in net.parameters()[::7]:
            analytic = p.grad
            old = p.data
            p.data = old + h; up = ((net(x) - 1.0) ** 2).data
            p.data = old - h; dn = ((net(x) - 1.0) ** 2).data
            p.data = old
            self.assertAlmostEqual(analytic, (up - dn) / (2 * h), places=4)


if __name__ == "__main__":
    unittest.main()
