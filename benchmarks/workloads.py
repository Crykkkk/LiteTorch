"""Identical inputs and parameters for the reference and candidate runtimes."""
from dataclasses import dataclass

import numpy as np
import torch
import litetorch as lt
import litetorch.nn as nn
from litetorch.optim import SGD


@dataclass(frozen=True)
class Profile:
    batch: int
    sequence: int
    hidden: int


# The large case exercises the GPT-2 Small MLP projection, not the full model.
PROFILES = {"smoke": Profile(2, 8, 32), "small": Profile(4, 64, 128),
            "gpt2": Profile(1, 128, 768)}


def pair(data, grad=False):
    array = np.asarray(data, dtype=np.float32)
    return lt.Tensor(array.tolist(), requires_grad=grad), torch.tensor(array, requires_grad=grad)


def check(actual, expected, *, atol=2e-5, rtol=2e-4):
    if list(actual.shape) != list(expected.shape):
        raise AssertionError(f"Shape mismatch: {actual.shape} vs {expected.shape}")
    array = np.asarray(actual.tolist(), dtype=np.float32).reshape(actual.shape)
    reference = expected.detach().cpu().numpy()
    if not np.isfinite(array).all() or not np.isfinite(reference).all():
        raise AssertionError("Found non-finite values")
    np.testing.assert_allclose(array, reference, atol=atol, rtol=rtol, equal_nan=False)
    return float(np.abs(array - reference).max(initial=0))


class TrainingPair:
    """A residual pre-norm MLP with matched initial state and independent SGD updates."""

    def __init__(self, profile, rng):
        h = profile.hidden
        shape = (profile.batch, profile.sequence, h)
        self.inputs = pair(rng.standard_normal(shape))
        self.targets = pair(rng.standard_normal(shape))
        self.models = []
        self.params = []
        for lib in (nn, torch.nn):
            model = lib.Sequential(lib.LayerNorm(h), lib.Linear(h, 4*h), lib.Tanh(),
                                   lib.Linear(4*h, h))
            self.models.append(model)
            self.params.append(list(model.parameters()))
        self.optimizers = SGD(self.params[0], lr=0.01), torch.optim.SGD(self.params[1], lr=0.01)
        self.losses = nn.MSELoss(), torch.nn.MSELoss()
        with lt.no_grad(), torch.no_grad():
            for i, (p, q) in enumerate(zip(*self.params, strict=True)):
                if i == 0:
                    data = np.ones(p.shape)
                elif p.dim() == 1:
                    data = np.zeros(p.shape)
                else:
                    data = rng.standard_normal(p.shape) / np.sqrt(p.shape[-1])
                a, b = pair(data)
                p.copy_(a)
                q.copy_(b)

    def step(self, index):
        model, opt = self.models[index], self.optimizers[index]
        x = self.inputs[index]
        opt.zero_grad()
        loss = self.losses[index](model(x) + x, self.targets[index])
        loss.backward()
        opt.step()
        return loss

    def verify_step(self):
        loss, baseline = self.step(0), self.step(1)
        loss_error = check(loss, baseline)
        grad_error = param_error = 0.0
        for p, q in zip(*self.params, strict=True):
            grad_error = max(grad_error, check(p.grad, q.grad))
            param_error = max(param_error, check(p, q))
        return dict(loss=loss.item(), reference_loss=baseline.item(), loss_max_abs=loss_error,
                    gradient_max_abs=grad_error, parameter_max_abs=param_error)
