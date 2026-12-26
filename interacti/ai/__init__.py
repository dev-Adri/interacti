"""Optional AI assistant that proposes one constraint between two bodies. See docs/AI.md."""
from .context import PickedPoint
from .proposal import physics_check

__all__ = ["ConstraintChatDialog", "PickedPoint", "physics_check"]


def __getattr__(name):          # keeps the non-UI parts importable without Qt
    if name == "ConstraintChatDialog":
        from .dialog import ConstraintChatDialog
        return ConstraintChatDialog
    raise AttributeError(name)
