"""Authentication helpers for the sample app."""

import hashlib

SESSION_TTL = 3600


class AuthError(Exception):
    """Raised when credentials are invalid."""


class SessionManager:
    """Creates and validates user sessions."""

    def __init__(self, secret: str) -> None:
        self.secret = secret

    @staticmethod
    def hash_password(password: str) -> str:
        return hashlib.sha256(password.encode()).hexdigest()

    def login(self, user: str, password: str, stored_hash: str) -> str:
        if self.hash_password(password) != stored_hash:
            raise AuthError(f"bad password for {user}")
        return f"{user}:{self.secret}"

    class Token:
        def refresh(self) -> None:
            pass


def require_login(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper
