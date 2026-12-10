"""Structural type aliases for the LanceDB objects the helpers touch.

These ``Protocol``s capture only the attributes/methods the example code calls,
so the shared helpers carry precise signatures without depending on lancedb's
concrete classes. They are referenced only from annotations and imported under
``TYPE_CHECKING``.
"""

from __future__ import annotations

from typing import Any, Protocol


class SchemaLike(Protocol):
    """A table schema exposing its column ``names`` (Arrow-style)."""

    names: list[str]


class QueryLike(Protocol):
    """A lazy query builder: ``search().select(...).where(...).limit(...).to_list()``."""

    def select(self, columns: list[str]) -> QueryLike: ...

    def where(self, predicate: str) -> QueryLike: ...

    def limit(self, n: int) -> QueryLike: ...

    def offset(self, n: int) -> QueryLike: ...

    def to_list(self) -> list[dict[str, object]]: ...


class JobLike(Protocol):
    """A server-side job handle (``lancedb.job.Job``; data access is method-only)."""

    def id(self) -> str | None: ...

    def status(self) -> str: ...

    def wait(self, timeout: Any = ...) -> Any: ...


class TableLike(Protocol):
    """The subset of a LanceDB table the helpers use."""

    schema: SchemaLike
    version: int

    def add_columns(self, transforms: Any = ..., *, computed: Any = ...) -> object: ...

    def refresh_column_async(self, column: str) -> JobLike: ...

    def checkout_latest(self) -> object: ...

    def count_rows(self, filter: str | None = ...) -> int: ...

    def search(self, *args: object, **kwargs: object) -> QueryLike: ...

    def add(self, data: Any) -> object: ...


class ConnectionLike(Protocol):
    """The subset of a LanceDB connection the helpers use."""

    def open_table(self, name: str) -> TableLike: ...

    def table_names(self, **kwargs: object) -> list[str]: ...

    def create_table(
        self, name: str, data: Any = ..., **kwargs: object
    ) -> TableLike: ...

    def drop_table(self, name: str) -> object: ...
