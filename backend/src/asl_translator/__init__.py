"""ASL Translator backend package.

Hexagonal architecture:
- domain/         Pure business rules. No framework imports.
- application/     Use-case orchestration and ports (interfaces).
- infrastructure/  Concrete adapters implementing application ports.
- api/             FastAPI transport layer (HTTP + WebSocket).
- config/          Environment-driven settings and DI wiring.
"""

__version__ = "0.1.0"
