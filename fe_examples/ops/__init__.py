"""Operational CLIs for the example database: ``jobs``, ``functions``, ``stats``,
``cleanup`` and ``delete-table``.

Each one is a small Typer app that takes the same three connection controls
(``--config``, ``--db-uri``, ``--log-level``) and opens the remote connection
through :func:`fe_examples.ops._common.open_connection`. They read and drop
only the prefixed example tables (``cfg.table_prefix``) and the ``fe_examples.*``
Functions; the shared ``fineweb_edu`` table is never a target.
"""
