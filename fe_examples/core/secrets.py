"""Named Secrets: store a credential once, bind it to Functions by name.

lancedb 0.41+ replaces ``env=`` (stored in the catalog in plaintext) with
database-scoped Secrets. ``create_secret`` stores a value, a Function is
registered with ``secrets=[EnvVarSecret(...)]``, and the service puts the value
in the named environment variable on the worker. No API returns a stored value,
so nothing here can log one either: helpers take a value only to send it.

The binding is part of what a Function version *is* (``bind_secrets`` folds it
into the registration request), so a version registered without the Secret is
a different version — :func:`fe_examples.core.functions.find_registered`
compares bindings for exactly that reason.
"""

from __future__ import annotations

import logging
from typing import Any

from fe_examples.core.config import Config

logger = logging.getLogger(__name__)

# The OpenAI key: stored once by `openai-setup`, read by every OpenAI Function
# from the variable the openai SDK already reads.
OPENAI_SECRET = "openai_api_key"  # noqa: S105 - the Secret's name, not a value
OPENAI_ENV_VAR = "OPENAI_API_KEY"


class MissingSecretError(RuntimeError):
    """A Function needs a Secret the database does not hold."""


def _is_missing(exc: Exception) -> bool:
    """A Secret that is not there.

    lancedb 0.42 raises ``SecretNotFoundError`` when the server says so over
    HTTP. The demos cluster serves Secret calls as SQL jobs instead, which fail
    as ``JobFailedError`` with the reason only in the message (checked
    2026-11-04), so that case is matched by its text. A bare 404 such as
    ``Route not found`` is neither: it means this client and the server
    disagree on the API, and is re-raised rather than read as "no Secret".
    A missing *namespace* reads as a missing Secret too (ENT-3370), which is
    why ``connect`` creates the example namespace first.
    """
    from lancedb.exceptions import JobFailedError
    from lancedb.remote.errors import SecretNotFoundError

    if isinstance(exc, SecretNotFoundError):
        return True
    return isinstance(exc, JobFailedError) and "does not exist" in str(exc)


def _is_conflict(exc: Exception) -> bool:
    """A create that found the name taken: ``AlreadyExistsError``, a 409, or its SQL-job text.

    Narrower than "conflict" anywhere in the message: a SQL commit conflict is
    not a taken name, and rotating on one would hide the real error.
    """
    from lancedb.remote.errors import AlreadyExistsError

    if isinstance(exc, AlreadyExistsError) or getattr(exc, "status_code", None) == 409:
        return True
    return "already exists" in str(exc).lower()


def secret_label(name: str, namespace_path: list[str] | None = None) -> str:
    """``fe_examples/openai_api_key`` — how logs and errors name a Secret."""
    return "/".join([*(namespace_path or []), name])


def ensure_secret(
    conn: Any, name: str, value: str, *, namespace_path: list[str] | None = None
) -> str:
    """Store ``value`` as the Secret ``name``. Returns ``"created"`` or ``"rotated"``.

    ``create_secret`` refuses a name that is taken, so that a create never
    silently becomes a rotation; here a rotation is what the caller wants, so
    a conflict falls through to ``alter_secret``. Every Function bound to the
    Secret picks up the new value from its next job, with no new version.
    """
    if not value:
        raise ValueError(f"refusing to store an empty Secret {name!r}")
    try:
        conn.create_secret(name, value, namespace_path=namespace_path or None)
    except Exception as exc:
        if not _is_conflict(exc):
            raise
        conn.alter_secret(name, value, namespace_path=namespace_path or None)
        return "rotated"
    return "created"


def secret_exists(
    conn: Any, name: str, *, namespace_path: list[str] | None = None
) -> bool:
    """Whether the database holds the Secret ``name``. Reads metadata, never the value."""
    try:
        conn.describe_secret(name, namespace_path=namespace_path or None)
    except Exception as exc:
        if _is_missing(exc):
            return False
        raise
    return True


def require_secret(conn: Any, binding: Any, *, hint: str) -> None:
    """Fail before registration when ``binding`` names a Secret that is not there.

    Registration would refuse it too, but only from inside the job, and the
    message cannot say how this repo creates the Secret. ``hint`` does.
    """
    path = binding.secret_namespace_path
    if secret_exists(conn, binding.secret_name, namespace_path=path):
        return
    raise MissingSecretError(
        f"Secret {secret_label(binding.secret_name, path)} does not exist; {hint}"
    )


def openai_secret(cfg: Config):
    """The binding every OpenAI Function is registered with.

    The Secret lives in the example namespace, beside the Functions that use
    it, and arrives as ``OPENAI_API_KEY`` — the variable the openai SDK reads
    without being told to.
    """
    from lancedb import EnvVarSecret

    return EnvVarSecret(
        secret_name=OPENAI_SECRET,
        env_variable=OPENAI_ENV_VAR,
        secret_namespace_path=cfg.namespace_path or None,
    )
