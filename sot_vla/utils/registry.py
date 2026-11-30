"""Name -> class registries so configs select implementations by string.

Role in the pipeline: e.g. ``ACTION_ENCODERS.build(cfg.enc.action.kind, **kw)``
picks DCT / chunk-AE / FAST without if-chains, and a misspelled config value
fails with the list of valid names.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, TypeVar

T = TypeVar("T")


class Registry:
    """A named mapping ``str -> callable`` populated with the ``@register`` decorator.

    Example:
        >>> VISION = Registry("vision_encoder")
        >>> @VISION.register("dinov2_b14")
        ... class DinoV2: ...
        >>> enc = VISION.build("dinov2_b14")
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: Dict[str, Callable[..., Any]] = {}

    def register(self, key: str) -> Callable[[T], T]:
        """Decorator registering a class/function under ``key`` (duplicate keys raise)."""

        def deco(obj: T) -> T:
            if key in self._items:
                raise KeyError(f"{self.name}: {key!r} already registered")
            self._items[key] = obj  # type: ignore[assignment]
            return obj

        return deco

    def get(self, key: str) -> Callable[..., Any]:
        """Return the registered object; KeyError lists the valid keys."""
        if key not in self._items:
            raise KeyError(f"{self.name}: unknown {key!r}; available: {sorted(self._items)}")
        return self._items[key]

    def build(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Instantiate/call the object registered under ``key``."""
        return self.get(key)(*args, **kwargs)

    def keys(self) -> List[str]:
        """Sorted list of registered keys."""
        return sorted(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items
