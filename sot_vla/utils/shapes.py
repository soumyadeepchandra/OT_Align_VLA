"""Shape assertions used at every public API boundary of sot_vla.

Role in the pipeline: every module that accepts or returns tensors calls
``check_shape`` on its inputs/outputs so that shape bugs fail loudly and early,
with a message naming the offending dimension.

Spec mini-language (space separated tokens):
    "B T D"      -> named dims; names are bound on first sight and must agree afterwards
    "B 7"        -> integer literal must match exactly
    "B _ D"      -> ``_`` matches any size without binding a name
    "... D"      -> ``...`` (at most once) matches zero or more leading/inner dims

Kept importable on Python 3.8 (eval envs import sot_vla.utils), so no ``X | Y``
runtime syntax; works on anything with a ``.shape`` (torch.Tensor, np.ndarray).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence


class ShapeError(ValueError):
    """Raised when a tensor's shape (or dtype) does not match its declared spec."""


def _shape_of(t: Any) -> tuple:
    """Return ``tuple(t.shape)``; raise ShapeError for objects without a shape."""
    if not hasattr(t, "shape"):
        raise ShapeError(f"object of type {type(t).__name__} has no .shape")
    return tuple(int(s) for s in t.shape)


def check_shape(
    t: Any,
    spec: str,
    name: str = "tensor",
    dims: Optional[Dict[str, int]] = None,
    **expected: int,
) -> Dict[str, int]:
    """Assert that ``t.shape`` matches ``spec`` and return the bound named dims.

    Args:
        t:        tensor/array with a ``.shape`` attribute, any dtype.
        spec:     space-separated spec, e.g. ``"B T D"`` (see module docstring).
        name:     label used in error messages (e.g. ``"x_v"``).
        dims:     optional dict of already-bound sizes shared across several calls
                  (updated in place), so ``check_shape(a, "B N", dims=d)`` then
                  ``check_shape(b, "B M", dims=d)`` also checks ``a`` and ``b`` agree on B.
        **expected: explicit required sizes, e.g. ``D=768``.
    Returns:
        bound: dict name -> int with every named dim in ``spec`` (plus ``expected``).
    Raises:
        ShapeError: on rank mismatch, literal mismatch, or inconsistent named dims.
    """
    # --- 1. Parse spec and the actual shape: str -> list[str], tensor -> tuple[int]
    tokens = spec.split()
    shape = _shape_of(t)
    if tokens.count("...") > 1:
        raise ValueError(f"spec {spec!r} may contain '...' at most once")

    # --- 2. Align tokens with dims (expand '...' to cover the extra dims)
    if "..." in tokens:
        i = tokens.index("...")
        n_fixed = len(tokens) - 1
        if len(shape) < n_fixed:
            raise ShapeError(f"{name}: expected rank >= {n_fixed} for {spec!r}, got {shape}")
        n_ellipsis = len(shape) - n_fixed
        aligned = list(zip(tokens[:i], shape[:i])) + list(
            zip(tokens[i + 1 :], shape[i + n_ellipsis :])
        )
    else:
        if len(shape) != len(tokens):
            raise ShapeError(f"{name}: expected rank {len(tokens)} for {spec!r}, got shape {shape}")
        aligned = list(zip(tokens, shape))

    # --- 3. Bind / verify each named dim: (token, size) pairs -> bound dict
    bound: Dict[str, int] = dict(dims) if dims is not None else {}
    for k, v in expected.items():
        if k in bound and bound[k] != v:
            raise ShapeError(f"{name}: dim {k} expected {v} but already bound to {bound[k]}")
        bound[k] = int(v)
    for tok, size in aligned:
        if tok == "_":
            continue
        if tok.lstrip("-").isdigit():
            if int(tok) != size:
                raise ShapeError(f"{name}: expected size {tok} in {spec!r}, got shape {shape}")
            continue
        if tok in bound and bound[tok] != size:
            raise ShapeError(
                f"{name}: dim {tok}={size} in shape {shape} conflicts with bound {tok}={bound[tok]}"
            )
        bound[tok] = size

    # --- 4. Propagate the bindings back to the caller's shared dict
    if dims is not None:
        dims.update(bound)
    return bound


def check_dtype(t: Any, allowed: Sequence[Any], name: str = "tensor") -> None:
    """Assert ``t.dtype`` is one of ``allowed`` (torch or numpy dtypes).

    Args:
        t:       tensor/array with a ``.dtype``.
        allowed: sequence of acceptable dtypes, e.g. ``(torch.float32, torch.bfloat16)``.
        name:    label for error messages.
    Raises:
        ShapeError: if the dtype is not allowed.
    """
    if t.dtype not in tuple(allowed):
        raise ShapeError(f"{name}: dtype {t.dtype} not in {tuple(allowed)}")
