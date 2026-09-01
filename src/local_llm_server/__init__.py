"""Local LLM Inference Server.

OpenAI-compatible API server for serving quantized open-weight models locally.
Offline-first with a mock model so endpoints can be tested without a GPU or
model download.
"""

from .server import app, MockModel, list_models, chat_completion

__all__ = ["app", "MockModel", "list_models", "chat_completion"]
__version__ = "0.1.0"
