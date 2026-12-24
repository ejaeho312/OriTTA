"""OriTTA: origin-recentered test-time adaptation."""
from .config import OriTTAConfig
from .method import OriTTA

__all__ = ["OriTTA", "OriTTAConfig"]
