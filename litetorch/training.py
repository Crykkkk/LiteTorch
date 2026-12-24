"""Train a LiteTorch GPT on synthetic sequences or memory-mapped token files."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

import litetorch as lt
from litetorch.gpt import GPT, GPTConfig


_CHECKPOINT_VERSION = 1
_TOKEN_DTYPES = {name: np.dtype(name).newbyteorder("<") for name in (
    "uint16", "uint32", "int32", "int64",
)}
_MIN_LOSS_SCALE = 2.0**-16
_MAX_LOSS_SCALE = 2.0**24


class TokenDataset:
    """Two read-only token streams with random contiguous next-token windows."""

    def __init__(self, train: np.ndarray, val: np.ndarray):
        self._splits = {}
        for split, source in (("train", train), ("val", val)):
            tokens = np.asarray(source)
            if tokens.ndim != 1 or tokens.dtype.kind not in "iu":
                raise ValueError(f"{split} must be a one-dimensional integer token stream")
            if tokens.flags.writeable or not tokens.flags.c_contiguous:
                tokens = tokens.copy()
                tokens.flags.writeable = False
            self._splits[split] = tokens
        self.directory: Path | None = None
        self._identity = None

    @classmethod
    def from_directory(cls, directory: str | Path, token_dtype: str = "uint16"):
        """Map train.bin and val.bin as raw little-endian integer token IDs."""
        if token_dtype not in _TOKEN_DTYPES:
            raise ValueError(f"Token dtype must be one of {', '.join(_TOKEN_DTYPES)}")
        directory = Path(directory).resolve()
        dtype = _TOKEN_DTYPES[token_dtype]
        splits = {}
        for split in ("train", "val"):
            path = directory / f"{split}.bin"
            nbytes = path.stat().st_size
            if nbytes == 0 or nbytes % dtype.itemsize:
                raise ValueError(f"{path} must contain a whole number of {token_dtype} tokens")
            splits[split] = np.memmap(path, dtype=dtype, mode="r")
        dataset = cls(**splits)
        dataset.directory = directory
        return dataset

    @classmethod
    def synthetic(cls, config: GPTConfig):
        """Create a small periodic sequence task without downloads or files."""
        period = min(config.vocab_size, 32)
        train = (np.arange(max(8192, 8 * config.block_size), dtype=np.int32) % period)
        val = (np.arange(max(2048, 2 * config.block_size), dtype=np.int32) + 7) % period
        return cls(train, val)

    def validate_length(self, block_size: int):
        for split, tokens in self._splits.items():
            if tokens.size <= block_size:
                raise ValueError(f"{split} requires at least {block_size + 1} tokens")

    def windows(self, split: str, rng: np.random.Generator, batch_size: int,
                block_size: int, vocab_size: int):
        tokens = self._splits[split]
        starts = rng.integers(tokens.size - block_size, size=batch_size)
        windows = tokens[starts[:, None] + np.arange(block_size + 1)]
        if windows.min() < 0 or windows.max() >= vocab_size:
            raise ValueError(f"{split} contains token IDs outside [0, {vocab_size})")

        return windows

    def sample(self, split: str, rng: np.random.Generator, batch_size: int,
               block_size: int, vocab_size: int, *, device: str = "cpu"):
        windows = self.windows(split, rng, batch_size, block_size, vocab_size)
        inputs = lt.from_numpy(np.ascontiguousarray(windows[:, :-1], dtype=np.int32))
        targets = lt.from_numpy(np.ascontiguousarray(windows[:, 1:], dtype=np.int32))
        return inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

    def _fingerprint(self):
        # Hash the mapping directly. Checkpointing never copies a mapped corpus into RAM.
        if self._identity is None:
            self._identity = {
                split: dict(dtype=tokens.dtype.str, count=tokens.size,
                            sha256=hashlib.sha256(tokens).hexdigest())
                for split, tokens in self._splits.items()
            }
        return self._identity


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 2
    grad_accum: int = 1
    lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dtype: str = "float32"
    seed: int = 0
    eval_every: int = 5
    eval_batches: int = 4
    initial_loss_scale: float = 32768.0
    loss_scale_growth_interval: int = 2000
    optimizer: str = "adamw"
    muon_lr: float = 0.006
    muon_momentum: float = 0.95
    sequence_length: int = 0  # zero selects the full position table

    def moment_keys(self, name, parameter):
        if self.optimizer == "muon" and name.startswith("blocks.") and parameter.dim() == 2:
            return ("momentum",)
        return ("exp_avg", "exp_avg_sq")

    def __post_init__(self):
        for name in ("batch_size", "grad_accum", "eval_batches", "loss_scale_growth_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "eval_every", "sequence_length"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.optimizer not in ("muon", "adamw") or not 0 <= self.muon_momentum < 1:
            raise ValueError("Invalid optimizer or Muon momentum")
        for name in ("lr", "weight_decay", "grad_clip", "muon_lr"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("AdamW betas must be in [0, 1)")
        if not _MIN_LOSS_SCALE <= self.initial_loss_scale <= _MAX_LOSS_SCALE:
            raise ValueError(f"initial_loss_scale must be in [{_MIN_LOSS_SCALE}, {_MAX_LOSS_SCALE}]")
        if self.dtype not in (lt.float32, lt.float16, lt.bfloat16):
            raise ValueError("dtype must be float32, float16, or bfloat16")


@dataclass(frozen=True)
class TrainStep:
    step: int
    loss: float | None
    seconds: float
    tokens: int
    grad_norm: float | None
    loss_scale: float
    updated: bool


@dataclass(frozen=True)
class EvalStep:
    step: int
    loss: float
    seconds: float
    tokens: int


class Trainer:
    """Single-device GPT trainer. Each recorded step consumes a full effective batch."""

    def __init__(self, model_config: GPTConfig, config: TrainConfig, dataset: TokenDataset,
                 *, device: str = "cpu", cuda_graph: bool = False, graph_optimizer: bool = False):
        if device == "cuda":
            device = "cuda:0"
        if device != "cpu" and not device.startswith("cuda:"):
            raise ValueError("device must be cpu, cuda, or cuda:N")
        if device == "cpu" and config.dtype != lt.float32:
            raise ValueError("Mixed-precision projections require CUDA")
        self.sequence_length = config.sequence_length or model_config.block_size
        if self.sequence_length > model_config.block_size:
            raise ValueError("sequence_length exceeds model block_size")
        dataset.validate_length(self.sequence_length)
        self.model = GPT(model_config, seed=config.seed, device=device)
        # The optional AdamW tail assumes a single FP32/BF16 microbatch.
        self.graph_optimizer = graph_optimizer or config.optimizer == "muon"
        self.graph_step = (lt.cuda.GPTStep(self.model, precision=config.dtype)
                           if (cuda_graph or self.graph_optimizer) and device.startswith("cuda:") and config.grad_accum == 1
                           and not model_config.dropout and config.dtype != lt.float16 else None)
        if config.optimizer == "muon" and self.graph_step is None:
            raise ValueError("Muon training requires CUDA, one microbatch, no dropout and FP32 or BF16")
        self.config = config
        self.dataset = dataset
        self.device = device
        self._rngs = {
            split: np.random.default_rng(seed)
            for split, seed in zip(("train", "val"), np.random.SeedSequence(config.seed).spawn(2))
        }
        # Deduplicate tied parameters and apply weight decay only to matrices.
        self._parameters = {}
        seen = set()
        for name, parameter in self.model.named_parameters():
            if id(parameter) not in seen:
                self._parameters[name] = parameter
                seen.add(id(parameter))
        groups = [
            {"params": [p for p in self._parameters.values() if (p.dim() >= 2) == decay],
             "weight_decay": config.weight_decay if decay else 0.0}
            for decay in (True, False)
        ]
        self._optimizer = lt.optim.AdamW(
            [group for group in groups if group["params"]], lr=config.lr,
            betas=(config.beta1, config.beta2),
        )
        self._loss_scale = config.initial_loss_scale if config.dtype == lt.float16 else 1.0
        self._finite_steps = 0
        self.train_history: list[TrainStep] = []
        self.eval_history: list[EvalStep] = []

    @property
    def step(self) -> int:
        return len(self.train_history)

    def _batch(self, split):
        cfg = self.model.config
        return self.dataset.sample(split, self._rngs[split], self.config.batch_size,
                                   self.sequence_length, cfg.vocab_size, device=self.device)

    def _batch_loss(self, split: str):
        x, y = self._batch(split)
        mixed = self.config.dtype != lt.float32
        with lt.autocast(self.config.dtype if mixed else lt.float16, enabled=mixed):
            return self.model(x, targets=y)

    def _synchronize(self):
        if self.device.startswith("cuda:"):
            lt.cuda.synchronize(self.device)

    def _update_scale(self, finite: bool):
        if self.config.dtype != lt.float16:
            return
        if not finite:
            self._loss_scale = max(_MIN_LOSS_SCALE, self._loss_scale / 2)
            self._finite_steps = 0
            return
        self._finite_steps += 1
        if self._finite_steps == self.config.loss_scale_growth_interval:
            self._loss_scale = min(_MAX_LOSS_SCALE, self._loss_scale * 2)
            self._finite_steps = 0

    def train_step(self) -> TrainStep:
        self.model.train()
        self._optimizer.zero_grad()
        self._synchronize()
        start = perf_counter()
        scale = self._loss_scale
        loss_factor = scale / self.config.grad_accum
        losses = []
        try:
            for _ in range(self.config.grad_accum):
                if self.graph_step is not None:
                    adam = (self._optimizer, self.config) if self.graph_optimizer else None
                    result = self.graph_step._run(*self._batch("train"), adam)
                    if isinstance(result, tuple):
                        return self._record_step(start, *result, scale, True)
                    losses.append(result)
                    continue
                loss = self._batch_loss("train")
                losses.append(lt.Tensor(loss, requires_grad=False))
                scaled = loss * loss_factor if loss_factor != 1 else loss
                scaled.backward(retain_graph=False)

            with lt.no_grad():
                mean = lt.stack(losses).sum() / len(losses)
                parameters = [p for p in self._parameters.values() if p.grad is not None]
                if not parameters:
                    raise RuntimeError("Training produced no gradients")
                fused = self.device.startswith("cuda:") and all(
                    p.grad.dtype == lt.float32 for p in parameters
                )
                if fused:
                    from clownpiece import tensor_impl as cp
                    for p in parameters:
                        if not p.grad.is_contiguous():
                            p.grad = p.grad.contiguous()
                    squared_norm = cp.cuda_squared_norm([p.grad._impl for p in parameters], 1 / scale)
                    norm = lt.Tensor(squared_norm, requires_grad=False).sqrt()
                else:
                    squared = []
                    for parameter in parameters:
                        if scale != 1:
                            parameter.grad = parameter.grad * (1 / scale)
                        squared.append(parameter.grad.pow(2).sum())
                    norm = lt.stack(squared).sum().sqrt()
                mean_loss, grad_norm = map(float, lt.stack([mean, norm]).numpy())
                finite = math.isfinite(mean_loss) and math.isfinite(grad_norm)
                if finite:
                    clip = self.config.grad_clip
                    factor = clip / grad_norm if 0 < clip < grad_norm else 1.0
                    if fused:
                        self._optimizer.step(grad_scale=factor / scale)
                    else:
                        if factor != 1:
                            for parameter in parameters:
                                parameter.grad = parameter.grad * factor
                        self._optimizer.step()
                elif self.config.dtype != lt.float16:
                    raise FloatingPointError("Training produced non-finite loss or gradients")
                self._update_scale(finite)
        finally:
            self._optimizer.zero_grad()

        self._synchronize()
        return self._record_step(start, mean_loss, grad_norm, scale, finite)

    def _record_step(self, start, mean_loss, grad_norm, scale, finite):
        result = TrainStep(
            step=self.step + 1,
            loss=mean_loss if math.isfinite(mean_loss) else None,
            seconds=perf_counter() - start,
            tokens=self.config.batch_size * self.config.grad_accum * self.sequence_length,
            grad_norm=grad_norm if math.isfinite(grad_norm) else None,
            loss_scale=scale,
            updated=finite,
        )
        self.train_history.append(result)
        return result

    def evaluate(self, batches: int | None = None) -> EvalStep:
        batches = self.config.eval_batches if batches is None else batches
        if type(batches) is not int or batches <= 0:
            raise ValueError("batches must be a positive integer")
        was_training = self.model.training
        self.model.eval()
        try:
            self._synchronize()
            start = perf_counter()
            with lt.no_grad():
                losses = [self._batch_loss("val") for _ in range(batches)]
                loss = (lt.stack(losses).sum() / batches).item()
            self._synchronize()
            if not math.isfinite(loss):
                raise FloatingPointError("Evaluation produced a non-finite loss")
            result = EvalStep(self.step, loss, perf_counter() - start,
                              batches * self.config.batch_size * self.sequence_length)
            self.eval_history.append(result)
            return result
        finally:
            self.model.train(was_training)

    def _history(self):
        return {"train": [asdict(row) for row in self.train_history],
                "val": [asdict(row) for row in self.eval_history]}

    def save_checkpoint(self, path: str | Path):
        """Atomically replace a checkpoint with JSON metadata and raw tensor bytes."""
        path = Path(path)
        state = self._optimizer.state
        steps = {
            name: state[parameter.param_id]["step"]
            for name, parameter in self._parameters.items() if parameter.param_id in state
        }
        metadata = {
            "version": _CHECKPOINT_VERSION,
            "model_config": asdict(self.model.config),
            "train_config": asdict(self.config),
            "device": self.device,
            "data": self.dataset._fingerprint(),
            "data_dir": str(self.dataset.directory) if self.dataset.directory else None,
            "model_rng": self.model.get_rng_state(),
            "sampler_rng": {split: rng.bit_generator.state for split, rng in self._rngs.items()},
            "loss_scale": self._loss_scale,
            "finite_steps": self._finite_steps,
            "adam_steps": steps,
            "history": self._history(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as stream:
                with ZipFile(stream, "w") as archive:
                    archive.writestr("metadata.json", json.dumps(metadata, allow_nan=False))
                    for name, tensor in self.model.state_dict().items():
                        if tensor is not None:
                            _write_tensor(archive, f"model/{name}", tensor)
                    for name in steps:
                        for moment in self.config.moment_keys(name, self._parameters[name]):
                            _write_tensor(archive, f"adam/{moment}/{name}",
                                          state[self._parameters[name].param_id][moment])
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def load_checkpoint(self, path: str | Path):
        """Restore one complete step boundary and preserve existing Parameter objects."""
        try:
            with ZipFile(path) as archive:
                metadata = _read_metadata(archive)
                if (GPTConfig(**metadata["model_config"]) != self.model.config
                        or TrainConfig(**metadata["train_config"]) != self.config):
                    raise ValueError("Checkpoint configuration does not match this trainer")
                if metadata["data"] != self.dataset._fingerprint():
                    raise ValueError("Checkpoint token data does not match this trainer's dataset")
                model_rng = _validated_rng(metadata["model_rng"]).bit_generator.state
                rngs = {split: _validated_rng(metadata["sampler_rng"][split]) for split in self._rngs}
                scale = metadata["loss_scale"]
                finite_steps = metadata["finite_steps"]
                if (not _MIN_LOSS_SCALE <= scale <= _MAX_LOSS_SCALE
                        or type(finite_steps) is not int
                        or not 0 <= finite_steps < self.config.loss_scale_growth_interval
                        or (self.config.dtype != lt.float16 and (scale != 1 or finite_steps != 0))):
                    raise ValueError("Invalid checkpoint loss scaler")
                train_history = [TrainStep(**row) for row in metadata["history"]["train"]]
                eval_history = [EvalStep(**row) for row in metadata["history"]["val"]]
                if (any(row.step != i for i, row in enumerate(train_history, 1))
                        or any(not 0 <= row.step <= len(train_history) for row in eval_history)):
                    raise ValueError("Invalid checkpoint step history")

                adam_steps = metadata["adam_steps"]
                model_targets = self.model.state_dict()
                entries = {"metadata.json"}
                entries.update(f"model/{name}" for name, tensor in model_targets.items()
                               if tensor is not None)
                entries.update(f"adam/{moment}/{name}" for name in adam_steps
                               for moment in self.config.moment_keys(name, self._parameters[name]))
                # Earlier checkpoints included the deterministic causal mask.
                if "model/_causal_mask" in archive.namelist():
                    entries.add("model/_causal_mask")
                if (adam_steps.keys() - self._parameters.keys() or entries != set(archive.namelist())
                        or len(entries) != len(archive.namelist())):
                    raise ValueError("Invalid checkpoint tensor entries")
                updates = sum(row.updated for row in train_history)
                if ((updates and adam_steps.keys() != self._parameters.keys())
                        or any(type(step) is not int or step != updates or step <= 0
                               for step in adam_steps.values())):
                    raise ValueError("Invalid checkpoint AdamW steps")

                # Stage checkpoint tensors before changing the live model or optimizer.
                model_state = {
                    name: _read_tensor(archive, f"model/{name}", tensor) if tensor is not None else None
                    for name, tensor in model_targets.items()
                }
                adam_state = {}
                for name, step in adam_steps.items():
                    parameter = self._parameters[name]
                    adam_state[parameter.param_id] = {
                        "step": step,
                        **{
                            moment: _read_tensor(archive, f"adam/{moment}/{name}", parameter)
                            .to(self.device, non_blocking=True)
                            for moment in self.config.moment_keys(name, self._parameters[name])
                        },
                    }
        except (BadZipFile, KeyError, OverflowError, TypeError, AttributeError, EOFError) as exc:
            raise ValueError(f"Invalid LiteTorch checkpoint {path}: {exc}") from exc

        with lt.no_grad():
            self.model.load_state_dict(model_state)
        self.model.set_rng_state(model_rng)
        self._optimizer.zero_grad()
        if self.graph_step and self.graph_optimizer:
            self.graph_step.clear()  # the incoming checkpoint owns new moment storage
        self._optimizer.state = adam_state
        self._rngs = rngs
        self._loss_scale, self._finite_steps = scale, finite_steps
        self.train_history, self.eval_history = train_history, eval_history


def _write_tensor(archive: ZipFile, name: str, tensor: lt.Tensor):
    array = tensor.numpy()
    little_endian = array.astype(array.dtype.newbyteorder("<"), copy=False)
    with archive.open(name, "w", force_zip64=True) as stream:
        stream.write(memoryview(little_endian.reshape(-1)).cast("B"))


def _read_tensor(archive: ZipFile, name: str, target: lt.Tensor):
    info = archive.getinfo(name)
    if info.file_size != target.nbytes:
        raise ValueError(f"Invalid size for checkpoint tensor {name}")
    dtype = np.dtype(target.dtype)
    storage_dtype = dtype if np.little_endian else dtype.newbyteorder("<")
    array = np.frombuffer(archive.read(info), dtype=storage_dtype).reshape(target.shape)
    return lt.from_numpy(array.astype(dtype, copy=False))


def _validated_rng(state):
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    return rng


def _read_metadata(archive: ZipFile):
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Checkpoint contains duplicate entries")
    if any(entry.compress_type != ZIP_STORED for entry in archive.infolist()):
        raise ValueError("Unsupported checkpoint compression")
    metadata = json.loads(archive.read("metadata.json"))
    if not isinstance(metadata, dict) or metadata.get("version") != _CHECKPOINT_VERSION:
        raise ValueError("Unsupported LiteTorch checkpoint format")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("tiny", "mini", "gpt2"), help="model size (default: tiny)")
    parser.add_argument("--steps", type=int, default=20, help="total training steps including resumed steps")
    parser.add_argument("--device", help="cpu, cuda, or cuda:N (default: cpu)")
    parser.add_argument("--data-dir", type=Path, help="directory with train.bin and val.bin")
    parser.add_argument("--token-dtype", choices=_TOKEN_DTYPES, help="token encoding (default: uint16)")
    parser.add_argument("--checkpoint", type=Path, help="save a checkpoint at the end")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="also save every N steps")
    parser.add_argument("--resume", type=Path, help="restore model, optimizer, and sampler state")
    parser.add_argument("--history", type=Path, help="write train and validation metrics as JSON")
    for name in ("block_size", "vocab_size", "n_layer", "n_head", "n_embd"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=int)
    parser.add_argument("--dropout", type=float)
    for field in fields(TrainConfig):
        option = f"--{field.name.replace('_', '-')}"
        if field.name == "dtype":
            parser.add_argument(option, choices=(lt.float32, lt.float16, lt.bfloat16))
        else:
            help_text = {
                "sequence_length": "training and validation window length (0 uses full context)",
                "eval_every": "validate every N steps, or 0 to disable",
                "grad_clip": "clip global gradient norm, or 0 to disable",
                "grad_accum": "microbatches per training step",
            }.get(field.name)
            parser.add_argument(option, type=type(field.default), help=help_text)
    parser.add_argument("--cuda-graph", action="store_true", help="Replay eligible CUDA forward and backward passes")
    parser.add_argument("--graph-optimizer", action="store_true", help="Capture eligible AdamW updates with forward/backward")
    args = parser.parse_args(argv)
    model_options = {f.name: getattr(args, f.name) for f in fields(GPTConfig)
                     if getattr(args, f.name) is not None}
    train_options = {f.name: getattr(args, f.name) for f in fields(TrainConfig)
                     if getattr(args, f.name) is not None}
    checkpoint_path = args.checkpoint or args.resume
    if args.steps < 0 or args.checkpoint_every < 0:
        parser.error("step counts must be non-negative")
    if args.checkpoint_every and checkpoint_path is None:
        parser.error("--checkpoint-every requires --checkpoint or --resume")
    if args.history and any(args.history.resolve() == path.resolve()
                            for path in (args.checkpoint, args.resume) if path):
        parser.error("--history must use a different path from the checkpoint")

    try:
        directory = args.data_dir
        token_dtype = args.token_dtype
        device = args.device
        if args.resume:
            if args.preset or model_options or train_options:
                parser.error("model and training options are restored from the checkpoint")
            with ZipFile(args.resume) as archive:
                metadata = _read_metadata(archive)
            model_config = GPTConfig(**metadata["model_config"])
            config = TrainConfig(**metadata["train_config"])
            directory = directory or metadata["data_dir"]
            token_dtype = token_dtype or np.dtype(metadata["data"]["train"]["dtype"]).name
            device = device or metadata["device"]
        else:
            model_config = GPTConfig.preset(args.preset or "tiny", **model_options)
            config = TrainConfig(**train_options)
        if directory:
            dataset = TokenDataset.from_directory(directory, token_dtype or "uint16")
        else:
            dataset = TokenDataset.synthetic(model_config)
        trainer = Trainer(model_config, config, dataset, device=device or "cpu", cuda_graph=args.cuda_graph,
                          graph_optimizer=args.graph_optimizer)
        if args.resume:
            trainer.load_checkpoint(args.resume)
        if args.steps < trainer.step:
            parser.error(f"--steps must be at least the saved step {trainer.step}")

        for _ in range(trainer.step, args.steps):
            result = trainer.train_step()
            loss = f"{result.loss:.6f}" if result.loss is not None else "non-finite"
            update = "" if result.updated else f" | update skipped at loss scale {result.loss_scale:g}"
            print(f"step {result.step:5d} | train loss {loss} | {result.seconds * 1e3:.1f} ms"
                  f" | {result.tokens / result.seconds:.0f} tokens/s{update}", flush=True)
            if config.eval_every and result.step % config.eval_every == 0:
                evaluation = trainer.evaluate()
                print(f"step {evaluation.step:5d} | val loss {evaluation.loss:.6f}"
                      f" | {evaluation.seconds * 1e3:.1f} ms", flush=True)
            if (args.checkpoint_every and result.step < args.steps
                    and result.step % args.checkpoint_every == 0):
                trainer.save_checkpoint(checkpoint_path)
        if checkpoint_path:
            trainer.save_checkpoint(checkpoint_path)
        if args.history:
            args.history.parent.mkdir(parents=True, exist_ok=True)
            args.history.write_text(json.dumps(trainer._history(), indent=2, allow_nan=False) + "\n")
    except (BadZipFile, KeyError, OSError, TypeError, ValueError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
