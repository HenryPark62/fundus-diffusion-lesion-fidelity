"""Generic name -> class registry, used identically by all three metric
families (global/lesion/uncertainty) so new metrics are added by
registration, never by branching on metric name elsewhere in the codebase.
"""

from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self._kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str):
        def decorator(cls: type[T]) -> type[T]:
            if name in self._items:
                raise ValueError(f"{self._kind} '{name}' is already registered")
            self._items[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        if name not in self._items:
            raise KeyError(f"Unknown {self._kind} '{name}'. Available: {list(self._items)}")
        return self._items[name]

    def names(self) -> list[str]:
        return list(self._items)

    def build(self, name: str, **kwargs) -> T:
        return self.get(name)(**kwargs)
