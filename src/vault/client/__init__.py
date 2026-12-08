"""HTTP client for the BRAIN API: read-only guard, throttle, auth and retries."""

from vault.client.auth import AuthError
from vault.client.brain import ApiError, BrainClient, RetryExhaustedError
from vault.client.guard import WriteBlockedError

__all__ = ["ApiError", "AuthError", "BrainClient", "RetryExhaustedError", "WriteBlockedError"]
