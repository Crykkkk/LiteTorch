"""Capture and replay pure LiteTorch forwards with static tensor metadata.

The first call for a signature runs eagerly and records tensor operations. Later
calls replay the plan with fresh tensors and autograd edges. Python control flow
must depend on guarded metadata or stable constants. Tensor data reads, in-place
operations and untracked tensor results use eager execution for that signature.
"""

import builtins
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from functools import update_wrapper
import math
import struct
from threading import Lock
from types import FunctionType, MethodType
from typing import Callable

from clownpiece.amp import projection_dtype
from clownpiece.autograd import engine
from clownpiece.autograd.no_grad import is_grad_enabled
from clownpiece.nn.module import Buffer, Module, Parameter
from clownpiece.tensor import Tensor, _graph_capture


_TENSOR_TYPES = (Tensor, Parameter, Buffer)
_LITERALS = (type(None), bool, int, float, str, bytes, type(Ellipsis))
_MODULE_STATE = {"_init_called", "_modules", "_parameters", "_buffers", "training"}


class _Unsupported(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _Value:
    id: int


@dataclass(frozen=True, slots=True)
class _Container:
    kind: type
    children: tuple


def _map_tree(value, tensor, container, literal):
    kind = type(value)
    if kind in _TENSOR_TYPES:
        return tensor(value)
    if kind in (list, tuple):
        return container(kind, tuple(_map_tree(item, tensor, container, literal) for item in value))
    if kind is dict and all(type(key) in _LITERALS for key in value):
        entries = tuple((literal(key), _map_tree(item, tensor, container, literal))
                        for key, item in value.items())
        return container(kind, entries)
    return literal(value)


def _literal(value):
    if type(value) in _LITERALS:
        return value
    if type(value) is slice and all(type(component) in (int, type(None))
                                    for component in (value.start, value.stop, value.step)):
        return value
    raise _Unsupported


def _literal_key(value):
    _literal(value)
    kind = type(value)
    if kind is float:
        value = struct.pack(">d", value)
    elif kind is slice:
        value = (value.start, value.stop, value.step)
    return kind, value


def _metadata(tensor):
    return (type(tensor), tuple(tensor.shape), tensor.dtype, tensor.device,
            tensor.stride(), tensor.storage_offset(), tensor.requires_grad,
            type(tensor.grad_fn))


class _Inputs:
    def __init__(self):
        self.tensors = []
        self.indices = {}

    def tensor_key(self, tensor):
        index = self.indices.get(id(tensor))
        if index is not None:
            return _Value(index)
        index = len(self.tensors)
        self.indices[id(tensor)] = index
        self.tensors.append(tensor)
        return _Value(index), _metadata(tensor)

    def guard(self, value):
        return _map_tree(value, self.tensor_key, lambda kind, children: (kind, children),
                         _literal_key)

    def module_key(self, module):
        modules = []
        for name, child in module.named_modules():
            state = getattr(type(child), "__lt_graph_state__", None)
            if state is None:
                config = tuple((key, self.guard(value)) for key, value in vars(child).items()
                               if key not in _MODULE_STATE)
            else:
                # Modules with non-literal metadata can describe the static
                # part of their forward or decline capture for this mode.
                constants = state(child)
                if constants is None:
                    raise _Unsupported
                config = self.guard(constants)
            tensors = tuple((key, id(value), self.tensor_key(value))
                            for key, value in (*child.named_parameters(recursive=False),
                                               *child.named_buffers(recursive=False)))
            modules.append((name, type(child), id(child), child.training, config, tensors))
        return tuple(modules)

    def closure_key(self, cell):
        try:
            value = cell.cell_contents
        except ValueError:
            raise _Unsupported from None
        if isinstance(value, Module):
            return self.module_key(value)
        return self.guard(value)


def _refs(value):
    if isinstance(value, _Value):
        yield value.id
    elif isinstance(value, _Container):
        children = (item for _, item in value.children) if value.kind is dict else value.children
        for child in children:
            yield from _refs(child)


@dataclass(frozen=True, slots=True)
class _Call:
    op: str
    invoke: Callable
    args: _Container
    kwargs: _Container
    result: _Value | _Container
    fused_from: tuple[str, ...] = ()

    def inputs(self):
        return tuple(_refs(self.args)) + tuple(_refs(self.kwargs))


@dataclass(frozen=True, slots=True)
class GraphNode:
    """One step in a plan. Input and output IDs refer to tensor values."""

    op: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    fused_from: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LiveRange:
    """A tensor reference's first and last step in a plan.

    A start of -1 denotes an input. A last use equal to the step count denotes
    a returned value. Autograd may retain tensors independently of the plan.
    """

    value_id: int
    start: int
    last_use: int


@dataclass(frozen=True, slots=True)
class GraphPlan:
    """An inspectable forward program for one guarded input signature."""

    nodes: tuple[GraphNode, ...]
    live_ranges: tuple[LiveRange, ...]
    input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    peak_live_values: int
    _run: Callable = field(repr=False, compare=False)

    @property
    def fusion_count(self):
        return sum(bool(node.fused_from) for node in self.nodes)


@dataclass(frozen=True, slots=True)
class CacheInfo:
    hits: int
    misses: int
    fallbacks: int
    size: int
    max_size: int


class _Trace:
    def __init__(self, tensors, grad, amp):
        self.known = {}
        # Strong references keep IDs stable throughout the eager capture only.
        self.values = []
        for tensor in tensors:
            self.add_value(tensor)
        self.input_count = len(tensors)
        self.calls = []
        self.grad = grad
        self.amp = amp
        self.broken = False

    def break_graph(self):
        self.broken = True

    def add_value(self, tensor):
        ref = _Value(len(self.values))
        self.values.append(tensor)
        self.known[id(tensor)] = (ref, tensor.grad_fn, tensor.output_nr, tensor.requires_grad)
        return ref

    def lookup(self, tensor):
        record = self.known.get(id(tensor))
        if record is not None:
            ref, grad_fn, output_nr, requires_grad = record
            if (tensor.grad_fn is grad_fn and tensor.output_nr == output_nr and
                    tensor.requires_grad == requires_grad):
                return ref
        raise _Unsupported

    def encode(self, value):
        return _map_tree(value, self.lookup, _Container, _literal)

    def record_result(self, result):
        if type(result) in (tuple, list) and result:
            return _Container(type(result), tuple(self.record_tensor(item) for item in result))
        return self.record_tensor(result)

    def record_tensor(self, tensor):
        if type(tensor) not in _TENSOR_TYPES or id(tensor) in self.known:
            raise _Unsupported
        return self.add_value(tensor)

    def call(self, op, invoke, args, kwargs):
        if self.broken:
            return invoke(*args, **kwargs)
        if self.grad != is_grad_enabled() or self.amp != projection_dtype():
            self.break_graph()
            return invoke(*args, **kwargs)

        try:
            operands = self.encode(args)
            keywords = self.encode(kwargs)
        except (RecursionError, _Unsupported):
            self.break_graph()
            return invoke(*args, **kwargs)

        token = _graph_capture.set(None)
        try:
            result = invoke(*args, **kwargs)
        finally:
            _graph_capture.reset(token)
        if op == "to" and args and result is args[0]:
            return result
        try:
            results = self.record_result(result)
        except _Unsupported:
            self.break_graph()
        else:
            self.calls.append(_Call(op, invoke, operands, keywords, results))
        return result

    def finish(self, result, fuse):
        if self.broken or not self.calls:
            return None
        try:
            outputs = self.encode(result)
        except (RecursionError, _Unsupported):
            return None
        calls = self.calls
        if fuse and not self.amp:
            calls = _fuse_linear(calls, outputs, self.values, self.grad)
        return _make_plan(calls, self.input_count, outputs)


def _linear_operands(transpose, x, bias, values, grad):
    if (not isinstance(x, _Value) or transpose.op != "transpose" or
            len(transpose.args.children) != 3 or transpose.kwargs.children):
        return None
    weight, dim0, dim1 = transpose.args.children
    if (not isinstance(weight, _Value) or type(dim0) is not int or type(dim1) is not int or
            dim0 not in range(-2, 2) or dim1 not in range(-2, 2) or dim0 % 2 == dim1 % 2):
        return None
    tx, tw, tb = (values[ref.id] for ref in (x, weight, bias))
    if tx.dim() < 2 or tw.dim() != 2 or tb.dim() != 1:
        return None
    if (tx.shape[-1] != tw.shape[-1] or tb.shape[0] != tw.shape[0] or
            not math.prod(tx.shape) or not math.prod(tw.shape)):
        return None
    # A reduced-precision CUDA epilogue can round after addition, whereas
    # the captured matmul rounds before addition.
    if not all(t.dtype == "float32" and t.device == tx.device and t.is_contiguous()
               for t in (tx, tw, tb)):
        return None
    if (grad and tx.device == "cpu" and not engine.native_enabled and
            any(t.requires_grad for t in (tx, tw, tb))):
        return None
    return _Container(tuple, (x, weight, bias))


def _fuse_linear(calls, outputs, values, grad):
    from litetorch import _linear

    use_count = Counter(_refs(outputs))
    producer = {}
    for index, call in enumerate(calls):
        use_count.update(call.inputs())
        for value_id in _refs(call.result):
            producer[value_id] = index

    rewritten = list(calls)
    for index, add in enumerate(calls):
        if add.op != "__add__" or len(add.args.children) != 2 or add.kwargs.children:
            continue
        product, bias = add.args.children
        if not isinstance(product, _Value) or not isinstance(bias, _Value):
            continue
        mm_index = producer.get(product.id)
        if mm_index is None or use_count[product.id] != 1:
            continue
        matmul = calls[mm_index]
        if matmul.op != "matmul" or len(matmul.args.children) != 2 or matmul.kwargs.children:
            continue
        x, transposed = matmul.args.children
        if not isinstance(transposed, _Value) or use_count[transposed.id] != 1:
            continue
        trans_index = producer.get(transposed.id)
        if trans_index is None:
            continue
        operands = _linear_operands(calls[trans_index], x, bias, values, grad)
        if operands is not None:
            rewritten[trans_index] = rewritten[mm_index] = None
            rewritten[index] = replace(add, op="linear", invoke=_linear, args=operands,
                                       fused_from=("transpose", "matmul", "__add__"))
    return [call for call in rewritten if call is not None]


def _lower(calls, input_ids, output, last_uses):
    # Emit only generated names and indices. User values are stored in the
    # function's constants, with no interpolation of their string forms.
    constants = []

    def render(value):
        if isinstance(value, _Value):
            return f"v{value.id}"
        if isinstance(value, _Container):
            if value.kind is dict:
                entries = ", ".join(f"{render(key)}: {render(item)}" for key, item in value.children)
                return "{" + entries + "}"
            items = ", ".join(render(item) for item in value.children)
            if value.kind is list:
                return "[" + items + "]"
            return "(" + items + ("," if len(value.children) == 1 else "") + ")"
        constants.append(value)
        return f"constants[{len(constants) - 1}]"

    lines = ["def replay(inputs):"]
    lines.extend(f"    v{value_id} = inputs[{value_id}]" for value_id in input_ids)
    lines.append("    del inputs")
    for index, call in enumerate(calls):
        arguments = [render(value) for value in call.args.children]
        if call.kwargs.children:
            arguments.append("**" + render(call.kwargs))
        target = render(call.result) if isinstance(call.result, _Value) else ", ".join(
            f"v{value_id}" for value_id in _refs(call.result)) + ","
        lines.append(f"    {target} = operations[{index}]({', '.join(arguments)})")
        if index in last_uses:
            names = ", ".join(f"v{value_id}" for value_id in last_uses[index])
            lines.append(f"    del {names}")
    lines.append(f"    return {render(output)}")
    scope = {"__builtins__": {}, "constants": tuple(constants),
             "operations": tuple(call.invoke for call in calls)}
    namespace = {}
    exec(builtins.compile("\n".join(lines), "<LiteTorch graph>", "exec"), scope, namespace)
    return namespace["replay"]


def _make_plan(calls, input_count, output):
    nodes = tuple(GraphNode(call.op, call.inputs(), tuple(_refs(call.result)), call.fused_from)
                  for call in calls)
    starts = dict.fromkeys(range(input_count), -1)
    ends = {}
    for index, node in enumerate(nodes):
        for value_id in node.outputs:
            starts[value_id] = ends[value_id] = index
        ends.update(dict.fromkeys(node.inputs, index))
    output_ids = tuple(_refs(output))
    ends.update(dict.fromkeys(output_ids, len(nodes)))
    input_ids = tuple(value_id for value_id in range(input_count) if value_id in ends)
    ranges = tuple(LiveRange(value_id, starts[value_id], ends[value_id]) for value_id in sorted(ends))
    last_uses = defaultdict(list)
    for lifetime in ranges:
        last_uses[lifetime.last_use].append(lifetime.value_id)
    live = peak = len(input_ids)
    for index, node in enumerate(nodes):
        live += len(node.outputs)
        peak = max(peak, live)
        live -= len(last_uses.get(index, ()))
    return GraphPlan(nodes, ranges, input_ids, output_ids, peak,
                     _lower(calls, input_ids, output, last_uses))


class _Compiled:
    def __init__(self, function, cache_size, fuse):
        self._function = function
        self._module = function if isinstance(function, Module) else None
        if self._module is None and isinstance(function, MethodType):
            if isinstance(function.__self__, Module):
                self._module = function.__self__
        self._cache_size = cache_size
        self._fuse = fuse
        self._lock = Lock()
        self._cache = OrderedDict()
        self._generation = 0
        self._hits = self._misses = self._fallbacks = 0
        self.plan = None
        update_wrapper(self, function, updated=())

    def _signature(self, args, kwargs):
        inputs = _Inputs()
        args_key = inputs.guard(args), inputs.guard(kwargs)
        function = self._function
        module_key = inputs.module_key(self._module) if self._module is not None else ()
        function_key = ()
        if isinstance(function, FunctionType):
            function_key = (function.__code__, inputs.guard(function.__defaults__),
                            inputs.guard(function.__kwdefaults__),
                            tuple(inputs.closure_key(cell) for cell in function.__closure__ or ()))
        elif self._module is None:
            raise _Unsupported
        grad, amp = is_grad_enabled(), projection_dtype()
        return (args_key, module_key, function_key, grad, amp), inputs.tensors

    def _fallback(self, args, kwargs):
        with self._lock:
            self._fallbacks += 1
            self.plan = None
        return self._function(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        if _graph_capture.get() is not None:
            return self._function(*args, **kwargs)
        try:
            key, inputs = self._signature(args, kwargs)
        except (RecursionError, _Unsupported):
            return self._fallback(args, kwargs)
        with self._lock:
            generation = self._generation
            if key in self._cache:
                self._hits += 1
                plan = self._cache[key]
                self._cache.move_to_end(key)
                self.plan = plan
                miss = False
            else:
                self._misses += 1
                miss = True
        if not miss:
            if plan is None:
                return self._fallback(args, kwargs)
            return plan._run(inputs)

        trace = _Trace(inputs, grad=key[-2], amp=key[-1])
        token = _graph_capture.set(trace)
        try:
            output = self._function(*args, **kwargs)
        finally:
            _graph_capture.reset(token)
        plan = trace.finish(output, self._fuse)
        with self._lock:
            if generation == self._generation:
                self._cache[key] = plan
                self._cache.move_to_end(key)
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
                self.plan = plan
                self._fallbacks += plan is None
        return output

    def cache_info(self):
        """Count guarded signature hits, misses and eager fallbacks."""
        with self._lock:
            return CacheInfo(self._hits, self._misses, self._fallbacks,
                             len(self._cache), self._cache_size)

    def clear_cache(self):
        """Forget plans and reset cache statistics."""
        with self._lock:
            self._generation += 1
            self._cache.clear()
            self._hits = self._misses = self._fallbacks = 0
            self.plan = None


def compile(function, *, cache_size=8, fuse=True):
    """Compile a pure function or ``nn.Module`` for guarded forward replay.

    Tensor shapes, strides, devices, dtypes, gradient flags, input aliases,
    scalar arguments and module state select the plan. Parameter and buffer
    contents stay live. Shape-dependent Python branches specialize to a guard.
    Keep global configuration stable or call ``clear_cache()`` after changing
    it. Run state updates and backward outside the compiled forward.

    A first call returns its eager result. Inspect the latest plan via ``plan``
    or disable graph rewrites with ``fuse=False`` for comparison.
    """
    if not callable(function):
        raise TypeError("compile expects a callable")
    if type(cache_size) is not int or cache_size < 1:
        raise ValueError("cache_size must be a positive integer")
    if type(fuse) is not bool:
        raise TypeError("fuse must be a bool")
    return _Compiled(function, cache_size, fuse)
