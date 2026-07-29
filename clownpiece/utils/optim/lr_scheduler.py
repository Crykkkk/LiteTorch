from .optimizer import Optimizer
from typing import List, Callable


class LRScheduler:
    def __init__(self, optimizer: Optimizer, last_epoch: int = -1):
        if not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be an Optimizer")
        if not isinstance(last_epoch, int):
            raise TypeError("last_epoch must be an integer")
        if last_epoch < -1:
            raise ValueError("last_epoch must be at least -1")

        self.optimizer = optimizer
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        # In this project a freshly constructed scheduler represents epoch 0,
        # so its first step advances to epoch 1.
        self.last_epoch = 0 if last_epoch == -1 else last_epoch

    def get_lr(self) -> List[float]:
        # Calculate new learning rates for each param_group.
        # To be implemented by subclasses with a closed-form formula based on self.last_epoch.
        raise NotImplementedError

    def step(self, epoch: int = None):
        if epoch is None:
            self.last_epoch += 1
        else:
            if not isinstance(epoch, int):
                raise TypeError("epoch must be an integer")
            if epoch < 0:
                raise ValueError("epoch must be non-negative")
            self.last_epoch = epoch

        learning_rates = self.get_lr()
        if len(learning_rates) != len(self.optimizer.param_groups):
            raise RuntimeError("optimizer parameter groups changed after scheduler creation")
        for group, learning_rate in zip(self.optimizer.param_groups, learning_rates):
            group["lr"] = learning_rate

    def get_last_lr(self) -> List[float]:
        return [group["lr"] for group in self.optimizer.param_groups]


class LambdaLR(LRScheduler):
    """
    Lambda learning rate scheduler.
    Applies a user-defined function to the learning rate.
    """
    def __init__(self, optimizer, lr_lambda: Callable[[int], float], last_epoch: int = -1):
        if not callable(lr_lambda):
            raise TypeError("lr_lambda must be callable")
        self.lr_lambda = lr_lambda
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        factor = self.lr_lambda(self.last_epoch)
        return [base_lr * factor for base_lr in self.base_lrs]


class ExponentialLR(LRScheduler):
    """
    Exponential learning rate scheduler.
    Multiplies the learning rate by a factor every epoch.
    """

    def __init__(self, optimizer, gamma: float = 0.1, last_epoch: int = -1):
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        return [base_lr * self.gamma ** self.last_epoch for base_lr in self.base_lrs]


class StepLR(LRScheduler):
    """
    Step learning rate scheduler.
    Decreases the learning rate by a factor every `step_size` epochs.
    """

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1):
        if not isinstance(step_size, int):
            raise TypeError("step_size must be an integer")
        if step_size <= 0:
            raise ValueError("step_size must be positive")
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        exponent = self.last_epoch // self.step_size
        return [base_lr * self.gamma ** exponent for base_lr in self.base_lrs]
