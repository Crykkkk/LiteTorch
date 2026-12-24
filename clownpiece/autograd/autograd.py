from collections import deque
import os
import queue
from . import engine
import threading
from typing import Dict, List, Optional, Union

from clownpiece.tensor import Tensor, ones_like, zeros_like
from clownpiece.amp import autocast
from clownpiece.autograd.no_grad import no_grad
from clownpiece.utils_ import wrap_tuple

"""
    Autograd Module
"""

# autograd/autograd.py
class Node():
    node_id: int
    next_edges: List["Edge"]

    def __init__(self):
        self.node_id = None
        self.next_edges = []
        
    def run(self, *args, **kargs):
        raise NotImplementedError("run method not implemented for abstract Node instance")
    
    # Graph-local node numbers are for diagnostics. Object identity stays
    # stable when a shared subgraph is traversed again.


class Edge():

    input_nr: int # the Edge points to the i-th input of target Node
    node: Optional[Node] # target node the Edge points to

    def __init__(self, input_nr: int, node: Optional[Node]):
        self.input_nr = input_nr
        self.node = node
    
    @staticmethod
    def gradient_edge(tensor: Tensor) -> "Edge":
        if not tensor.requires_grad:
            return Edge(0, None)
        if tensor.grad_fn is not None:
            return Edge(tensor.output_nr, tensor.grad_fn)
        from clownpiece.autograd.function import AccumulateGrad
        return Edge(0, AccumulateGrad(tensor))


class GraphRoot(Node):
    """
    Root node in the computation graph.
    """

    def __init__(self, tensor: Tensor, grad: Tensor):
      # your implement here
      super().__init__()
      # step1. store the grad
      self.grad = grad
      self.tensor = tensor
      # step2. create a single edge points to tensor.grad_fn
      self.next_edges = [Edge.gradient_edge(tensor)]
    
    def run(self, *args, **kargs):
      return self.grad

class NodeTask():
   """
   NodeTask wraps a Node and all its input. 
   It's a ready-to-run Node in GraphTask.
   """

   base: "GraphTask"
   node: Node
   inputs: List[Tensor]
   
   def __init__(self, node: Node, inputs: List[Tensor], base: "GraphTask"):
      self.base = base
      self.node = node
      self.inputs = inputs
      
   def run(self):
      # your implement here

      # step1. run the node with inputs
      if getattr(self.node, "_released", False):
          raise RuntimeError("Backward graph already released")
      if hasattr(self.node, "_run_backward"):
          grad_inputs = self.node._run_backward(self.inputs)
          if not self.base.retain_graph and hasattr(self.node, "ctx"):
              self.node.ctx = None
              self.node._released = True
      else:
          grad_inputs = self.node.run(*self.inputs)
      grad_inputs = wrap_tuple(grad_inputs)

      # step2. fill the input buffer in GraphTask
      for grad_input, edge in zip(grad_inputs, self.node.next_edges):
         if edge.node is not None and grad_input is not None:
               self.base.fill_input(
                  node=edge.node,
                  input_grad=grad_input,
                  input_nr=edge.input_nr,
               )
      # 这个地方本来理解错了抽象结构，而且没用后面的轮子


class GraphTask():
    
    """
    GraphTask wraps the execution of a computation graph.
    """
    
    roots: List[Node] # GraphRoots instances
    nodes: List[Node] # all nodes in the computation graph
    dependencies: Dict[Node, int] # count of inbound degree for topological sort
    inputs_buffer: Dict[Node, List[Tensor]] # inputs_buffer to accumulate intermediate results.
    
    def __init__(self, roots: List[Node], retain_graph=True):
        self.retain_graph = retain_graph
        roots = wrap_tuple(roots)
        roots = [root for root in roots if root is not None]
        
        if not roots:
            raise ValueError("roots is empty")
    
        self.roots = roots
        self.nodes = []
        self.dependencies = {}
        self.inputs_buffer = {}
        self.lock = threading.Lock()
        self._construct_graph()
        
    # helper function to assign node_id and initialize self.nodes, dependencies and inputs_buffer

    def _construct_graph(self):
        pending = deque()
        visited = set()

        def add_node(node):
            visited.add(id(node))
            node.node_id = len(self.nodes)
            self.nodes.append(node)
            self.dependencies[node] = 0
            self.inputs_buffer[node] = []
            pending.append(node)

        for root in self.roots:
            if id(root) not in visited:
                add_node(root)

        while pending:
            node = pending.popleft()

            for edge in node.next_edges:
                target = edge.node
                if target is None:
                    continue

                if id(target) not in visited:
                    add_node(target)

                self.dependencies[target] += 1

                buffer = self.inputs_buffer[target]
                while len(buffer) <= edge.input_nr:
                    buffer.append(None)
        
    # execute
    def run(self):
        # Single-device eager execution parallelizes within CPU kernels.
        if os.getenv("CT_AUTOGRAD_PARALLEL") == "1":
            return self._run_multi_thread()
        with no_grad():
            return self._run_single_thread()

    def _run_single_thread(self):
        # perform topological sort to execute the graph
        ready = deque(
            NodeTask(root, [], self)
            for root in self.roots
        )
        while ready:
            task = ready.popleft()
            task.run()  

            for edge in task.node.next_edges:
                target = edge.node
                if target is None:
                    continue

                self.dependencies[target] -= 1

                if self.dependencies[target] == 0:
                    inputs = self.inputs_buffer.pop(target)
                    ready.append(NodeTask(target, inputs, self))

    def _run_multi_thread(self):
        ready = queue.Queue()

        for root in self.roots:
            ready.put(NodeTask(root, [], self))

        worker_count = min(len(self.nodes), os.cpu_count() or 1)
        errors = []

        def worker():
            while True:
                task = ready.get()

                try:
                    if task is None:
                        return

                    task.run()
                    new_tasks = []

                    with self.lock:
                        for edge in task.node.next_edges:
                            target = edge.node
                            if target is None:
                                continue

                            self.dependencies[target] -= 1

                            if self.dependencies[target] == 0:
                                inputs = self.inputs_buffer.pop(target)
                                new_tasks.append(NodeTask(target, inputs, self))

                    for new_task in new_tasks:
                        ready.put(new_task)

                except BaseException as error:
                    with self.lock:
                        errors.append(error)
                finally:
                    ready.task_done()

        workers = [
            threading.Thread(target=worker)
            for _ in range(worker_count)
        ]

        for thread in workers:
            thread.start()

        ready.join()

        for _ in workers:
            ready.put(None)

        for thread in workers:
            thread.join()

        if errors:
            raise errors[0]
                    
    # accumulate input_grad to self.inputs_buffer[node][input_nr]
    def fill_input(self, node: Node, input_grad: Tensor, input_nr: int):
        with self.lock:
            buffer = self.inputs_buffer[node]

            while len(buffer) <= input_nr:
                buffer.append(None)

            if buffer[input_nr] is None:
                buffer[input_nr] = input_grad
            else:
                buffer[input_nr] = buffer[input_nr] + input_grad
        # 跟之前类似，区分初始化和累加


"""
    Execute backward pass.    
"""
def backward(tensors: Union[Tensor, List[Tensor]], grads: Optional[Union[Tensor, List[Tensor]]] = None,
             *, retain_graph: bool = True):
    """Propagate all roots together. Use retain_graph=False to free saved activations."""
    tensors = wrap_tuple(tensors)
    if grads is None:
        grads = tuple(ones_like(t) for t in tensors)
    else:
        grads = wrap_tuple(grads)
    if len(tensors) != len(grads):
        raise ValueError("Expected one gradient per output")
    for t, grad in zip(tensors, grads):
        if not isinstance(grad, Tensor) or not isinstance(t, Tensor):
            raise TypeError("Expected tensors and tensor gradients")
        if t.shape != grad.shape or t.device != grad.device:
            raise ValueError("Gradient shape and device must match the output")
    with autocast(enabled=False), no_grad():
        grads = tuple(g if g.dtype == t.dtype else g.to(dtype=t.dtype) for t, g in zip(tensors, grads))
        if engine.native_enabled:
            engine.run(tensors, grads, retain_graph)
        else:
            roots = [GraphRoot(t, g) for t, g in zip(tensors, grads) if t.requires_grad]
            GraphTask(roots, retain_graph).run()
