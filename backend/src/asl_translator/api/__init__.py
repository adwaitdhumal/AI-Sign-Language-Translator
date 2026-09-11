"""FastAPI transport layer.

This package is the only place allowed to know about HTTP/WebSocket
concerns. It calls into `application/services` - it must never contain
business logic itself (see the project's architecture rules).
"""
