import inspect
import math
from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp


class Module(ABC):
    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # ensure subclasses implement all abstract methods
        if not inspect.isabstract(cls):
            # register subclasses as pytrees, allows me to jit compile the forward methods
            # requires the implementation of tree_flatten and tree_unflatten methods
            jax.tree_util.register_pytree_node_class(cls)

    # return properties containing pytrees and jax arrays as children and any other properties as auxiliary data
    # rule of thumb is to have dynamic objects that you want traced as children and static data as auxiliary data
    @abstractmethod
    def tree_flatten(self) -> Any: ...

    # return the subclass, using aux_data and children to repopulate properties
    @classmethod
    @abstractmethod
    def tree_unflatten(cls, aux_data: Any, children: Any) -> Any: ...

    @abstractmethod
    def forward(self, X: jax.Array) -> jax.Array: ...


class Sequential(Module):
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
        _ = aux_data
        # python evaluates indexing before unpacking
        return cls(*children[0])

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        out = self.modules[0].forward(X)
        for module in self.modules[1:]:
            out = module.forward(out)
        return out


class Embedding(Module):
    def __init__(
        self, key: jax.Array, num_embeddings: int, embedding_dims: int
    ) -> None:
        """
        Stores the lookup table in float32.
        """

        if num_embeddings <= 0:
            raise ValueError(
                f"Embedding.__init__: num_embeddings should be more than 0, found {num_embeddings}"
            )
        if embedding_dims <= 0:
            raise ValueError(
                f"Embedding.__init__: embedding_dims should be more than 0, found {embedding_dims}"
            )
        self.table = jax.random.normal(
            key, shape=(num_embeddings, embedding_dims), dtype=jnp.float32
        )

    def tree_flatten(self) -> tuple[tuple[jax.Array], None]:
        return (self.table,), None

    # type signature for tree_unflatten is just the unpacking of the return types in tree_flatten
    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[jax.Array]) -> Embedding:
        _ = aux_data
        obj = cls.__new__(cls)
        obj.table = children[0]
        return obj

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        """
        Casts the final lookup to bfloat16.
        """

        f32_lookup = self.table[X]
        bf16_lookup = f32_lookup.astype(jnp.bfloat16)
        return bf16_lookup


class LayerNorm(Module):
    def __init__(
        self, normalized_shape: int | tuple[int, ...], eps: float = 1e-5
    ) -> None:
        """
        Stores gamma and beta in float32.
        """

        if type(normalized_shape) is int:
            normalized_shape = (normalized_shape,)
        if not normalized_shape:
            raise ValueError("LayerNorm.__init__: received an empty shape")
        if eps <= 0:
            raise ValueError(
                f"LayerNorm.__init__: eps should be more than 0, found {eps}"
            )
        self.gamma = jnp.ones(normalized_shape, dtype=jnp.float32)
        self.beta = jnp.zeros(normalized_shape, dtype=jnp.float32)
        self.eps = eps

    def tree_flatten(self) -> tuple[tuple[jax.Array, jax.Array], float]:
        return (self.gamma, self.beta), self.eps

    @classmethod
    def tree_unflatten(
        cls, aux_data: float, children: tuple[jax.Array, jax.Array]
    ) -> LayerNorm:
        obj = cls.__new__(cls)
        obj.gamma, obj.beta = children
        obj.eps = aux_data
        return obj

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        """
        Casts inputs to float32 before computation and returns the normalized output as bfloat16.
        """

        f32_X = X.astype(jnp.float32)
        # keepdims is needed here to ensure the calculated mean and std_dev are broadcastable and broadcast correctly to X
        if len(self.gamma.shape) == 1:
            mean = jnp.mean(f32_X, axis=-1, keepdims=True)
            std_dev = jnp.sqrt(jnp.var(f32_X, axis=-1, keepdims=True) + self.eps)
        else:
            mean = jnp.mean(f32_X, axis=(-2, -1), keepdims=True)
            std_dev = jnp.sqrt(jnp.var(f32_X, axis=(-2, -1), keepdims=True) + self.eps)
        f32_norm = (f32_X - mean) / std_dev * self.gamma + self.beta
        bf16_norm = f32_norm.astype(jnp.bfloat16)
        return bf16_norm


class RMSNorm(Module):
    def __init__(
        self, normalized_shape: int | tuple[int, ...], eps: float | None = None
    ) -> None:
        """
        Stores gamma in float32
        """

        if type(normalized_shape) is int:
            normalized_shape = (normalized_shape,)
        if not normalized_shape:
            raise ValueError("RMSNorm.__init__: received an empty shape")
        if eps is None:
            eps = float(jnp.finfo(jnp.float32).eps)
        if eps <= 0:
            raise ValueError(
                f"RMSNorm.__init__: eps should be more than 0, found {eps}"
            )
        self.gamma = jnp.ones(normalized_shape, dtype=jnp.float32)
        self.eps = eps

    def tree_flatten(self) -> tuple[tuple[jax.Array], float]:
        return (self.gamma,), self.eps

    @classmethod
    def tree_unflatten(cls, aux_data: float, children: tuple[jax.Array]) -> RMSNorm:
        obj = cls.__new__(cls)
        obj.gamma = children[0]
        obj.eps = aux_data
        return obj

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        """
        Casts inputs to float32 before computation and returns the normalized output as bfloat16.
        """

        f32_X = X.astype(jnp.float32)
        # keepdims is needed here to ensure the calculated mean is broadcastable and broadcasts correctly to X
        if len(self.gamma.shape) == 1:
            rms = jnp.sqrt((f32_X**2).mean(axis=-1, keepdims=True) + self.eps)
        else:
            rms = jnp.sqrt((f32_X**2).mean(axis=(-2, -1), keepdims=True) + self.eps)
        f32_norm = f32_X / rms * self.gamma
        bf16_norm = f32_norm.astype(jnp.bfloat16)
        return bf16_norm


class Linear(Module):
    def __init__(
        self, key: jax.Array, in_features: int, out_features: int, bias: bool = True
    ) -> None:
        """
        Stores weights and biases in float32.
        """

        if in_features <= 0:
            raise ValueError(
                f"Linear.__init__: in_features should be more than 0, found {in_features}"
            )
        if out_features <= 0:
            raise ValueError(
                f"Linear.__init__: out_features should be more than 0, found {out_features}"
            )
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
        _ = aux_data
        obj = cls.__new__(cls)
        obj.W, obj.b = children
        return obj

    @jax.jit
    def forward(self, X: jax.Array) -> jax.Array:
        """
        Casts weights, biases and inputs to bfloat16 before computation. Returns the output in bfloat16 as well.
        """

        bf16_X = X.astype(jnp.bfloat16)
        bf16_W = self.W.astype(jnp.bfloat16)
        bf16_out = bf16_X @ bf16_W.T
        if self.b is not None:
            bf16_b = self.b.astype(jnp.bfloat16)
            return bf16_out + bf16_b
        return bf16_out
