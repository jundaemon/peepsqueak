import inspect
import math
from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp


class Module(ABC):
    """
    An abstract base class for all deep neural network components.
    """

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if not inspect.isabstract(cls):
            # register subclasses as pytrees, allows me to jit compile the forward methods
            # requires the implementation of tree_flatten and tree_unflatten methods
            jax.tree_util.register_pytree_node_class(cls)

    @abstractmethod
    def tree_flatten(self) -> Any: ...

    @classmethod
    @abstractmethod
    def tree_unflatten(cls, aux_data: Any, children: Any) -> Any: ...

    @abstractmethod
    def state_dict(self, prefix: str = "") -> dict[str, jax.Array]: ...

    @abstractmethod
    def forward(self, X: jax.Array) -> jax.Array: ...


class Sequential(Module):
    """
    A class turned pytree, for a sequence of neural network components.
    The state dictionary and forward pass is returned or executed in the order which the modules were passed in.

    Must receive more than 0 modules.
    """

    def __init__(self, *args: Module) -> None:
        if not args:
            raise ValueError("Sequential.__init__: received 0 arguments")
        self.modules = args

    def tree_flatten(self) -> tuple[tuple[tuple[Module, ...]], None]:
        return (self.modules,), None

    @classmethod
    def tree_unflatten(
        cls, aux_data: None, children: tuple[tuple[Module, ...]]
    ) -> Sequential:
        # python evaluates indexing before unpacking
        return cls(*children[0])

    def state_dict(self, prefix: str = "") -> dict[str, jax.Array]:
        state = {}
        for i, module in enumerate(self.modules):
            state |= module.state_dict(prefix=f"{prefix}{i}.")
        return state

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        out = self.modules[0].forward(X)
        for module in self.modules[1:]:
            out = module.forward(out)
        return out


class Linear(Module):
    def __init__(
        self, key: jax.Array, in_features: int, out_features: int, bias: bool = True
    ) -> None:
        W_key, b_key = jax.random.split(key)
        # bound for Kaiming uniform distribution in fan in mode
        W_bound = math.sqrt(6 / in_features)
        self.W = jax.random.uniform(
            W_key,
            shape=(out_features, in_features),
            dtype=jnp.float32,
            minval=-W_bound,
            maxval=W_bound,
        )
        if bias:
            # bound for LeCun uniform distribution
            b_bound = 1 / math.sqrt(in_features)
            self.b = jax.random.uniform(
                b_key,
                shape=(out_features,),
                dtype=jnp.float32,
                minval=-b_bound,
                maxval=b_bound,
            )
        else:
            self.b = None

    def tree_flatten(self) -> tuple[tuple[jax.Array, jax.Array | None], None]:
        return (self.W, self.b), None

    @classmethod
    def tree_unflatten(
        cls, aux_data: None, children: tuple[jax.Array, jax.Array | None]
    ) -> Linear:
        obj = cls.__new__(cls)
        obj.W, obj.b = children
        return obj

    def state_dict(self, prefix: str = "") -> dict[str, jax.Array]:
        state = {f"{prefix}weight": self.W}
        if self.b is not None:
            state[f"{prefix}bias"] = self.b
        return state

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        """
        Forward pass for the Linear class.
        Casts weights, biases and inputs to bfloat16 before computation. Returns the output as bfloat16 as well.
        """

        bf16_X = X.astype(jnp.bfloat16)
        bf16_W = self.W.astype(jnp.bfloat16)
        bf16_out = bf16_X @ bf16_W.T
        if self.b is not None:
            bf16_b = self.b.astype(jnp.bfloat16)
            return bf16_out + bf16_b
        return bf16_out


if __name__ == "__main__":
    model = Sequential(
        Linear(jax.random.key(0), 10, 12),
        Linear(jax.random.key(0), 12, 1),
    )
    X = jnp.arange(10)
    z = model.forward(X)
    print(z)
    print(z.dtype)
    print(model.state_dict())
