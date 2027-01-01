import math
from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike


class Module(ABC):
    """
    Abstract base class for all deep neural network components.
    """

    @abstractmethod
    def parameters(self) -> tuple[jax.Array, ...]: ...
    @abstractmethod
    def state_dict(self, prefix: str = "") -> dict[str, jax.Array]: ...
    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...


def _cast[T](params: T, dtype: DTypeLike) -> T:
    """
    Cast a tree of arrays to the desired dtype.
    If an array is already of the desired dtype, it's a no-op.
    """

    return jax.tree.map(
        lambda x: x.astype(dtype) if x.dtype != dtype else x, tree=params
    )


@jax.jit
def _linear_forward(params: tuple[jax.Array, ...], X: jax.Array) -> jax.Array:
    """
    A jitted function for the forward pass in a linear layer, a separate function because I can't compile a class method.
    Runs on the assumption that weights are the first item in params and the optional biases are the second item in params,
    which is true with how Linear.parameters() is written.

    Casts params and X into bfloat16 before computation, returns the output as bfloat16 as well.
    All forward pass functions will follow this process of casting into the desired dtype before computation.
    """

    bf16_params = _cast(params, dtype=jnp.bfloat16)
    bf16_X = _cast(X, dtype=jnp.bfloat16)
    bf16_W = bf16_params[0]
    bf16_b = bf16_params[1] if len(bf16_params) == 2 else None
    bf16_z = bf16_X @ bf16_W.T + bf16_b if bf16_b is not None else bf16_X @ bf16_W.T
    return bf16_z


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

    def parameters(self) -> tuple[jax.Array, ...]:
        params = (self.W,)
        if self.b is not None:
            params += (self.b,)
        return params

    def state_dict(self, prefix: str = "") -> dict[str, jax.Array]:
        state = {f"{prefix}weight": self.W}
        if self.b is not None:
            state[f"{prefix}bias"] = self.b
        return state

    def forward(self, X: jax.Array) -> jax.Array:
        return _linear_forward(self.parameters(), X)
