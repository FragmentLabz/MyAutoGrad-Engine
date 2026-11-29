"""
The autograd engine: a scalar `Value` that remembers how it was computed,
so it can push gradients backwards through that computation (backpropagation).
"""
import math


class Value:
    """A single number plus its gradient and a link to the values that produced it."""

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0  # d(final output) / d(this value); filled in by backward()
        # Each op sets this to a closure that adds its local gradient into its inputs.
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op  # just for debugging / graph drawing
        self.label = label

    # ---------- basic arithmetic ----------

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(a+b)/da = 1, d(a+b)/db = 1 -> gradient flows through unchanged
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # d(a*b)/da = b, d(a*b)/db = a
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant int/float powers supported"
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad

        out._backward = _backward
        return out

    # ---------- activations / elementwise functions ----------

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "ReLU")

        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad  # d(e^x)/dx = e^x

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    # ---------- backpropagation ----------

    def backward(self):
        """Fill in .grad for every Value that contributed to this one."""
        # Topological sort: a node must appear after everything it depends on,
        # so walking the list in reverse visits each node only after all its
        # consumers have already pushed their gradient into it.
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)

        self.grad = 1.0  # d(self)/d(self)
        for v in reversed(topo):
            v._backward()

    # ---------- derived ops (built from the primitives above, so no new calculus) ----------

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other ** -1

    def __radd__(self, other):  # 2 + Value
        return self + other

    def __rsub__(self, other):  # 2 - Value
        return (-self) + other

    def __rmul__(self, other):  # 2 * Value
        return self * other

    def __rtruediv__(self, other):  # 2 / Value
        return Value(other) * self ** -1

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
