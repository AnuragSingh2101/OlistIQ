"""
API Module - FastAPI Service
"""
from .main import app
from .routes import router
from .schemas import *

__all__ = ["app", "router"]