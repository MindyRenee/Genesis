"""Live code hotload — source edits rebind into the running mind.

A mind that must die to be fixed loses continuity every time it is
healed. The watcher polls the source tree for changed
``.py`` files, reloads the affected modules with ``importlib.reload``,
and rebinds live instances to their new classes:

- The ``Mind`` instance itself: a fresh class composed from the
  current mixin classes — ``mind.Mind`` directly when ``mind.py``
  reloaded (its bases resolve to the already-reloaded mixins), or a
  rebuilt ``type()`` when only mixin modules changed.
- Every other live instance of a reloaded class, found by a GC pass
  rather than a graph walk so a rebind reaches objects held anywhere
  — deques, callbacks, worker locals.

State rides through untouched: ``__class__`` assignment keeps every
instance attribute. Slot-incompatible classes (a ``slots=True``
dataclass that changed layout) skip the rebind with a ``TypeError`` —
fresh instances still get the new code on next construction, which
covers short-lived objects like turns and workspace items.

Reload is not transactional per module graph: a half-saved file fails
``importlib.reload`` and retries on the next mtime change. The watcher
defers while a user turn holds ``_foreground_active`` so a reload
never adds latency to a reply.
"""

from __future__ import annotations

import gc
import importlib
import logging
import os
import sys
from types import ModuleType

logger = logging.getLogger(__name__)


def _resolve_class(cls: type) -> type:
    """The class object ``cls``'s module currently exports, or ``cls``.

    After ``importlib.reload`` the module namespace holds a new class
    object with the same name; following ``__module__``/``__qualname__``
    reaches it without any bookkeeping.
    """
    mod = sys.modules.get(cls.__module__)
    if mod is None:
        return cls
    obj: object = mod
    for part in cls.__qualname__.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return cls
    return obj if isinstance(obj, type) else cls


class HotReloader:
    """Watches the source tree and rebinds edits into a running Mind."""

    def __init__(self, mind: object) -> None:
        self._mind = mind
        self._mtimes: dict[str, float] = {}
        self.reloads = 0
        self.last_error: str | None = None
        self._snapshot()

    # ── change detection ────────────────────────────────────────────

    # Directories never watched — dependency and cache trees dwarf the
    # real source and are never her code.
    _SKIP_DIRS = frozenset(
        (".venv", "venv", "__pycache__", ".git", "node_modules", ".pytest_cache")
    )

    @staticmethod
    def _iter_py():
        from Self_World.Python.infrastructure.paths import sys_path_roots

        for root in sys_path_roots():
            for dirpath, dirs, files in os.walk(str(root)):
                dirs[:] = [d for d in dirs if d not in HotReloader._SKIP_DIRS]
                for name in files:
                    if name.endswith(".py"):
                        yield os.path.join(dirpath, name)

    def _snapshot(self) -> None:
        for path in self._iter_py():
            try:
                self._mtimes[path] = os.path.getmtime(path)
            except OSError:
                continue

    def changed_modules(self) -> dict[str, ModuleType]:
        """Modules whose source file's mtime moved since the last pass.

        Only modules already in ``sys.modules`` are candidates — a new
        or never-imported file has no live instances to rebind.
        """
        changed: list[str] = []
        for path in self._iter_py():
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if self._mtimes.get(path) != mtime:
                changed.append(path)
                self._mtimes[path] = mtime
        if not changed:
            return {}
        by_file = {
            os.path.realpath(str(getattr(m, "__file__", "") or "")): m
            for m in list(sys.modules.values())
        }
        mods: dict[str, ModuleType] = {}
        for path in changed:
            mod = by_file.get(os.path.realpath(path))
            if mod is not None:
                mods[mod.__name__] = mod
        return mods

    # ── reload + rebind ─────────────────────────────────────────────

    def reload_changed(self) -> list[str] | None:
        """Reload changed modules and rebind live instances.

        Returns the names of modules that reloaded cleanly, or ``None``
        when nothing changed. Modules that fail to reload retry on the
        next mtime change; their live objects keep the old code.
        """
        mods = self.changed_modules()
        if not mods:
            return None
        reloaded: dict[str, ModuleType] = {}
        # 'mind' last — its class statement composes the mixins, so it
        # must rebind after they do.
        for name in sorted(mods, key=lambda n: n.rsplit(".", 1)[-1] == "mind"):
            mod = mods[name]
            try:
                importlib.reload(mod)
            except Exception as e:
                self.last_error = f"{name}: {e!r}"
                logger.debug("hotload reload failed for %s", name, exc_info=True)
                continue
            reloaded[name] = mod
        if not reloaded:
            return None
        try:
            self._rebind_mind()
        except Exception as e:
            self.last_error = f"mind rebind: {e!r}"
            logger.debug("hotload mind rebind failed", exc_info=True)
        rebound = self._rebind_instances(set(reloaded))
        self.reloads += 1
        logger.info(
            "hotload: reloaded %s, rebound %d live objects",
            sorted(reloaded),
            rebound,
        )
        return sorted(reloaded)

    def _rebind_mind(self) -> None:
        """Point the mind instance at the current composed Mind class."""
        mind = self._mind
        old = type(mind)
        new = self._current_mind_class(old)
        if new is not old:
            mind.__class__ = new

    @staticmethod
    def _current_mind_class(old: type) -> type:
        """The class the mind instance should carry after a reload.

        If ``mind.py`` itself reloaded, its ``Mind`` already composes
        the fresh mixins. If only mixin modules changed, rebuild the
        class with the same namespace but resolved bases — methods
        copied over still see the module's globals (a reload mutates
        the module dict in place).
        """
        mod = sys.modules.get(old.__module__)
        if mod is not None:
            fresh = getattr(mod, old.__name__, None)
            if isinstance(fresh, type) and fresh is not old:
                return fresh
        bases = tuple(_resolve_class(b) for b in old.__bases__)
        if all(n is o for o, n in zip(old.__bases__, bases, strict=False)):
            return old
        ns = {k: v for k, v in vars(old).items() if k not in ("__dict__", "__weakref__")}
        return type(old.__name__, bases, ns)

    @staticmethod
    def _rebind_instances(reloaded_names: set[str]) -> int:
        """Rebind every live instance of a reloaded class.

        A GC pass reaches objects wherever they are held — thought
        deques, callback registries, worker locals — without walking
        the (enormous) reference graph. Per-class resolution happens
        once; slot-incompatible rebinding is marked so other instances
        of that class are not retried.
        """
        rebound = 0
        resolved: dict[type, type | None] = {}
        for obj in gc.get_objects():
            t = type(obj)
            if t.__module__ not in reloaded_names:
                continue
            if t not in resolved:
                resolved[t] = _resolve_class(t)
            new = resolved[t]
            if new is None or new is t:
                continue
            try:
                obj.__class__ = new
            except TypeError:
                resolved[t] = None
                continue
            rebound += 1
        return rebound
