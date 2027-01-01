import math
from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp


class Module(ABC):
    @abstractmethod
    def parameters(self) -> tuple[jax.Array, ...]: ...
    @abstractmethod
    def state_dict(self, prefix: str = "") -> dict[str, jax.Array]: ...
    @abstractmethod
    def forward(self, X: jax.Array) -> jax.Array: ...


# register this class as a pytree, allows me to jit compile the forward method
# requires the declaration of tree_flatten and tree_unflatten methods
@jax.tree_util.register_pytree_node_class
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

    def tree_flatten(self):
        return (self.W, self.b), None

    @classmethod
    def tree_unflatten(
        cls, aux_data: None, children: tuple[jax.Array, jax.Array | None]
    ) -> Linear:
        obj = cls.__new__(cls)
        obj.W, obj.b = children
        return obj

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

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        bf16_X = X.astype(jnp.bfloat16)
        bf16_W = self.W.astype(jnp.bfloat16)
        bf16_z = bf16_X @ bf16_W.T
        if self.b is not None:
            bf16_b = self.b.astype(jnp.bfloat16)
            return bf16_z + bf16_b
        return bf16_z
