"""Small method registry shared by learned stages."""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Callable

from .capabilities import require


@dataclass
class Method:
    key: str
    fn: Callable
    requires: tuple[str, ...] = ()


@dataclass
class Registry:
    name: str
    _methods: dict[str, Method] = field(default_factory=dict)

    def register(self, key: str, *, requires: tuple[str, ...] = ()):
        def decorator(fn: Callable) -> Callable:
            self._methods[key] = Method(key, fn, requires)
            return fn
        return decorator

    def methods(self) -> list[str]: return sorted(self._methods)

    def run(self, key: str, *args, **kwargs):
        if key not in self._methods:
            suggestion = difflib.get_close_matches(key, self.methods(), n=1)
            suffix = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            raise KeyError(f"{self.name}: unknown method '{key}'. Choose from {self.methods()}.{suffix}")
        method = self._methods[key]
        if method.requires:
            require(*method.requires)
        return method.fn(*args, **kwargs)
