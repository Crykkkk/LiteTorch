"""Single-slot GPT training graph with SGD or Trainer-owned AdamW/Muon."""
from threading import Lock
from time import perf_counter
import math
import os

from clownpiece import tensor_impl as cp
from clownpiece.autograd import engine, is_grad_enabled, no_grad
from clownpiece.autograd.flash import use_flash
from clownpiece.amp import autocast
from clownpiece.tensor import Tensor, empty, zeros_like


class GPTStep:
    """Run one fresh batch per call. lr=None leaves the update to the caller.

    The first eligible call records and launches once. Other shapes fall back
    to eager execution. Losses are snapshots. Like zero_grad followed by an
    in-place backward, gradient buffers are borrowed until the next replay.
    Call clear() before changing the model structure or retuning its GEMMs.
    """

    def __init__(self, model, *, precision="float32", lr=None, fuse_sgd=True):
        from .gpt import GPT
        if type(model) is not GPT or not model.token_embedding.weight.is_cuda:
            raise ValueError("GPTStep requires a CUDA GPT model")
        if precision not in ("float32", "float16", "bfloat16"):
            raise ValueError("Unsupported precision")
        if lr is not None and (not math.isfinite(lr) or lr < 0):
            raise ValueError("Invalid SGD learning rate")
        self.model, self.precision, self.lr = model, precision, lr
        self.fuse_sgd = fuse_sgd
        self._lock = Lock()
        self._graph = self._key = None
        self._mask = None
        self._refs = self._outputs = self._moments = ()
        self.captures = self.replays = self.fallbacks = 0
        self.capture_ms = 0.0

    def clear(self):
        with self._lock:
            self._graph = self._key = None
            self._mask = None
            self._refs = self._outputs = self._moments = ()

    def stats(self):
        details = self._graph.stats() if self._graph else (0,) * 7
        return dict(captures=self.captures, replays=self.replays, fallbacks=self.fallbacks,
                    capture_ms=self.capture_ms, nodes=details[0], arena_bytes=details[1],
                    blocks=details[2], allocation_requests=details[3], fused_updates=details[4],
                    recycled_weights=details[5], grouped_vectors=details[6])

    def _backward(self, x, y):
        mixed = self.precision != "float32"
        with autocast(self.precision if mixed else "float16", enabled=mixed):
            loss = self.model(x, targets=y)
        loss.backward(retain_graph=False)
        return Tensor(loss, requires_grad=False)

    def _capture(self, tokens, params, adam):
        start = perf_counter()
        model = self.model
        length = tokens.shape[1]
        cfg = model.config
        if not use_flash(self.precision, cfg.n_embd // cfg.n_head, 0):
            model._mask(length, tokens.device)
        # Distinct placeholders even when the first batch aliases x and y.
        x, y = (empty(tokens.shape, device=tokens.device, dtype="int32") for _ in range(2))
        inputs = [x._impl, y._impl, model._positions[:length]._impl]
        outputs = []
        # Allocate moments before capture on the execution stream. Commit new
        # state to the optimizer only after the first valid, finite update.
        moments = []
        recycle = []
        if adam:
            optimizer, cfg = adam
            names = {p.param_id: name for name, p in model.named_parameters()}
            # Only GPT's private Linear matrices have a single cast followed
            # by dX then dW. Embeddings (including the tied head) stay FP32.
            if (engine.native_enabled and self.precision == "bfloat16" and cfg.optimizer == "adamw"
                    and os.getenv("LT_RECYCLE_WEIGHTS") != "0"):
                recycle = [i for i, p in enumerate(params) if names[p.param_id].startswith("blocks.")
                           and p.dim() == 2 and math.prod(p.shape) % 4 == 0
                           and not p._impl.storage_offset and p._impl.is_contiguous()]
            for p in params:
                state = optimizer.state.get(p.param_id)
                if state is None:
                    state = {key: zeros_like(p) for key in cfg.moment_keys(names[p.param_id], p)}
                    state["step"] = 0
                moments.append(state)
            if any(m["step"] != moments[0]["step"] for m in moments):
                raise RuntimeError("Inconsistent AdamW step counters")

        def record():
            if adam:
                cp._capture_adamw([s["momentum" if "momentum" in s else "exp_avg"]._impl for s in moments],
                                  [s["exp_avg_sq"]._impl if "exp_avg_sq" in s else None for s in moments],
                                  cfg.lr, cfg.beta1, cfg.beta2, cfg.weight_decay, cfg.grad_clip,
                                  cfg.muon_lr, cfg.muon_momentum, recycle, os.getenv("LT_GROUP_VECTORS") != "0")
            loss = self._backward(x, y)
            outputs.extend([loss, *(p.grad for p in params)])
            return [t._impl for t in outputs]

        try:
            self._graph = cp._CudaStepGraph(inputs, [p._impl for p in params], self.lr, self.fuse_sgd, record)
        finally:
            for p in params:
                p.grad = None
        self._mask = model._mask_cache  # keep the recorded mask alive across eager fallbacks
        self._outputs, self._moments = outputs, moments
        self.capture_ms += 1000 * (perf_counter() - start)
        self.captures += 1

    def __call__(self, tokens, targets):
        return self._run(tokens, targets)

    def _run(self, tokens, targets, adam=None):
        if not is_grad_enabled():
            raise RuntimeError("GPTStep needs gradient tracking")
        with self._lock:
            model = self.model
            params = tuple(model.parameters())
            for p in params:
                p.grad = None
            state = model.__lt_graph_state__()
            # Tensor equality is elementwise. Pin and compare actual storage
            # wrappers by identity so replacement cannot replay stale pointers.
            refs = (model._positions._impl, *(p._impl for p in params))
            key = (tuple(tokens.shape), tokens.device, self.precision, self.lr, self.fuse_sgd, state, adam)
            changed = (len(refs) != len(self._refs) or
                       any(a is not b for a, b in zip(refs, self._refs)))
            if adam and self._moments:
                # A failed first launch followed by an eager step can replace
                # the provisional moments. Never resume on detached storage.
                changed |= any(m["step"] != self._moments[0]["step"] or adam[0].state.get(p.param_id, m) is not m
                               for p, m in zip(params, self._moments))
            eligible = (cp.cuda_graph_ready() and model.training and state is not None and tokens.dim() == 2
                        and tokens.shape == targets.shape and tokens.device == targets.device
                        and tokens.is_cuda and tokens.dtype in ("int32", "int64")
                        and targets.dtype in ("int32", "int64") and all(p.requires_grad for p in params))
            if not eligible or (self._graph and (changed or key != self._key)):
                if adam and adam[1].optimizer == "muon":
                    if not eligible:
                        raise RuntimeError("Muon requires an eligible fixed-shape training graph")
                    self._graph = None  # recapture changed storage or model state
                else:
                    self.fallbacks += 1
                    loss = self._backward(tokens, targets)
                    if self.lr is not None:
                        with no_grad():
                            for p in params:
                                if p.grad is not None:
                                    p.add_(p.grad, alpha=-self.lr)
                    return loss

            if not self._graph:
                self._capture(tokens, params, adam)
                self._key, self._refs = key, refs
            if adam:
                step = self._moments[0]["step"] + 1
                loss, norm = self._graph.replay(tokens._impl, targets._impl, step)
                self.replays += 1
                if not math.isfinite(loss) or not math.isfinite(norm):
                    raise FloatingPointError("Training produced non-finite loss or gradients")
                for p, m in zip(params, self._moments):
                    m["step"] = step
                    adam[0].state[p.param_id] = m
                return loss, norm
            self._graph.replay(tokens._impl, targets._impl, 0)
            self.replays += 1
            for p, grad in zip(params, self._outputs[1:]):
                p.grad = grad
            with no_grad():
                return self._outputs[0].clone()
