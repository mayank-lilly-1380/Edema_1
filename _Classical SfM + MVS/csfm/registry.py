"""A tiny method registry used by every stage.

Each stage module creates one ``Registry`` and decorates its method functions::

    FEATURES = Registry("features")

    @FEATURES.register("sift")
    def _sift(image, max_features=4000, **kw): ...

    @FEATURES.register("disk", requires=("torch", "kornia"))
    def _disk(image, **kw): ...

The notebook then selects a method by name. The registry validates the name
(suggesting close matches) and checks declared capability requirements *before*
calling, turning a missing optional dependency into a clear message.
"""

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
    doc: str = ""


@dataclass
class Registry:
    name: str
    _methods: dict[str, Method] = field(default_factory=dict)

    def register(self, key: str, *, requires: tuple[str, ...] = ()):
        def decorator(fn: Callable) -> Callable:
            if key in self._methods:
                raise ValueError(f"{self.name}: method '{key}' already registered")
            self._methods[key] = Method(key, fn, tuple(requires), (fn.__doc__ or "").strip())
            return fn

        return decorator

    # -- introspection ------------------------------------------------------
    def methods(self) -> list[str]:
        return sorted(self._methods)

    def requirements(self, key: str) -> tuple[str, ...]:
        return self._get(key).requires

    def describe(self) -> str:
        lines = [f"[{self.name}] available methods:"]
        for key in self.methods():
            m = self._methods[key]
            req = f"  (requires: {', '.join(m.requires)})" if m.requires else ""
            summary = m.doc.splitlines()[0] if m.doc else ""
            lines.append(f"  - {key}{req}: {summary}")
        return "\n".join(lines)

    # -- dispatch -----------------------------------------------------------
    def _get(self, key: str) -> Method:
        if key not in self._methods:
            suggestion = difflib.get_close_matches(key, self.methods(), n=1)
            hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            raise KeyError(
                f"{self.name}: unknown method '{key}'. "
                f"Choose one of {self.methods()}.{hint}"
            )
        return self._methods[key]

    def run(self, key: str, *args, **kwargs):
        method = self._get(key)
        if method.requires:
            require(*method.requires)
        return method.fn(*args, **kwargs)
