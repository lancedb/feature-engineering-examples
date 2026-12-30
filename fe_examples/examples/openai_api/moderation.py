"""Function: OpenAI Moderations as safety features, one request per chunk of rows.

The Moderations endpoint is free and takes an array of inputs, so a batch goes
out in chunks of ``BATCH_ROWS``. Each row gets ``mod_flagged``, the category
with the highest score and that score, one score per category, and
``mod_status``. Every field carries the ``mod_`` prefix so a second binding on
the same table (``openai-rate``) can keep its own ``status``.

Error handling follows AUTHORING §3c: NULL or blank text and a row OpenAI
rejects get neutral values and a status; an account problem raises at once
and names ``openai-setup``; anything else raises, so the rows stay NULL and
the next refresh computes them.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.package_specs import openai_pip
from fe_examples.core.types import input_schema, nullable_input, struct_out

MODEL = "omni-moderation-latest"
BATCH_ROWS = 32
MAX_CHARS = 24_000
MAX_RETRIES = 5
TIMEOUT_S = 120.0
CATEGORIES = (
    "harassment",
    "harassment/threatening",
    "hate",
    "hate/threatening",
    "illicit",
    "illicit/violent",
    "self-harm",
    "self-harm/instructions",
    "self-harm/intent",
    "sexual",
    "sexual/minors",
    "violence",
    "violence/graphic",
)


def category_column(category: str) -> str:
    """``self-harm/intent`` -> ``mod_self_harm_intent``."""
    return "mod_" + category.replace("/", "_").replace("-", "_")


MODERATION_FIELDS = (
    "mod_flagged",
    "mod_top_category",
    "mod_top_score",
    *(category_column(c) for c in CATEGORIES),
    "mod_status",
)


class openai_moderation:
    """Moderation scores per row; neutral values and a status when nothing was scored."""

    def __init__(self, model: str = "", max_retries: int = 0):
        self.model = model or MODEL
        self.max_retries = int(max_retries) or MAX_RETRIES
        self._client = None
        self._rejected_streak = 0

    def _load(self):
        if self._client is None:
            import openai  # the key arrives as OPENAI_API_KEY through the Secret

            self._client = openai.OpenAI(
                max_retries=self.max_retries, timeout=TIMEOUT_S
            )
        return self._client

    @staticmethod
    def _column(category: str) -> str:
        return "mod_" + category.replace("/", "_").replace("-", "_")

    def _type(self) -> pa.DataType:
        fields = [
            pa.field("mod_flagged", pa.bool_(), nullable=False),
            pa.field("mod_top_category", pa.string(), nullable=False),
            pa.field("mod_top_score", pa.float64(), nullable=False),
        ]
        fields += [
            pa.field(self._column(c), pa.float64(), nullable=False) for c in CATEGORIES
        ]
        fields.append(pa.field("mod_status", pa.string(), nullable=False))
        return pa.struct(fields)

    def _blank(self, status: str) -> dict:
        row = {
            "mod_flagged": False,
            "mod_top_category": "",
            "mod_top_score": float("nan"),
        }
        row.update({self._column(c): float("nan") for c in CATEGORIES})
        row["mod_status"] = status
        return row

    def _row(self, result: Any) -> dict:
        scores = result.category_scores
        raw = (
            scores.model_dump(by_alias=True)
            if hasattr(scores, "model_dump")
            else dict(scores)
        )
        values = {c: float(raw.get(c) or 0.0) for c in CATEGORIES}
        top = max(CATEGORIES, key=lambda c: values[c])
        row = {
            "mod_flagged": bool(result.flagged),
            "mod_top_category": top,
            "mod_top_score": values[top],
        }
        row.update({self._column(c): values[c] for c in CATEGORIES})
        row["mod_status"] = "ok"
        return row

    @staticmethod
    def _check_account(exc: Exception) -> None:
        """401, 403, an unknown model or no quota: no retry can help, and the fix is the key."""
        status = getattr(exc, "status_code", None)
        code = getattr(exc, "code", None)
        if status in (401, 403, 404) or code == "insufficient_quota":
            # Not chained: OpenAI's message can echo a masked fragment of the key.
            raise RuntimeError(
                f"OpenAI refused the request: HTTP {status} ({code or '-'}). Check the "
                "key and the model, then rotate the key with "
                "`OPENAI_API_KEY=sk-... uv run openai-setup`."
            ) from None

    @staticmethod
    def _check_request(exc: Exception) -> None:
        """A 400 naming a request parameter (model, dimensions, questions), not the row.

        Every row would be refused the same way, and a neutral value is never
        recomputed, so this fails the job and leaves the rows NULL.
        """
        param = str(getattr(exc, "param", None) or "")
        if param and not param.startswith("input"):
            status = getattr(exc, "status_code", None)
            code = getattr(exc, "code", None)
            raise RuntimeError(
                f"OpenAI refused the request's {param!r}: HTTP {status} "
                f"({code or '-'}). Every row would be refused the same way."
            ) from None

    def _check_batch(self, rejected: int, sent: int) -> None:
        """Rejections with no success in between point at the request, not the rows.

        Counted on the instance, across batches, so it still fires when the
        worker hands over one row at a time. Any batch with a success resets it.
        """
        if not sent:
            return
        if rejected < sent:
            self._rejected_streak = 0
            return
        self._rejected_streak += rejected
        if self._rejected_streak >= 2:
            raise RuntimeError(
                f"OpenAI rejected {self._rejected_streak} rows in a row with no "
                "success in between, which points at the request (model or "
                "parameters), not at the rows; they stay NULL."
            )

    def _moderate(self, texts: list) -> list:
        """Results for ``texts`` in order; ``None`` for a text OpenAI rejects."""
        import openai

        try:
            out = self._load().moderations.create(model=self.model, input=texts)
            return list(out.results)
        except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
            self._check_request(exc)
            if len(texts) == 1:
                return [None]
        except openai.APIStatusError as exc:
            self._check_account(exc)
            raise
        # One text in the chunk was refused: ask singly, so only it goes neutral.
        return [self._moderate([t])[0] for t in texts]

    def __call__(self, text: pa.Array) -> pa.Array:
        rows: list = [None] * len(text)
        todo = []
        for position, value in enumerate(text):
            raw = value.as_py()
            if raw is None or not str(raw).strip():
                rows[position] = self._blank("empty")
            else:
                todo.append((position, str(raw)[:MAX_CHARS]))
        rejected = 0
        for start in range(0, len(todo), BATCH_ROWS):
            chunk = todo[start : start + BATCH_ROWS]
            results = self._moderate([t for _, t in chunk])
            for (position, _), result in zip(chunk, results, strict=True):
                rejected += result is None
                rows[position] = (
                    self._blank("rejected") if result is None else self._row(result)
                )
        self._check_batch(rejected, len(todo))
        return pa.array(rows, type=self._type())

    def close(self) -> None:
        self._client = None


def moderation_schema() -> pa.Schema:
    """The output schema, built from the same ``CATEGORIES`` the body reads."""
    return struct_out(
        mod_flagged=pa.bool_(),
        mod_top_category=pa.string(),
        mod_top_score=pa.float64(),
        **{category_column(c): pa.float64() for c in CATEGORIES},
        mod_status=pa.string(),
    )


def build_moderation_udf(cfg: Any):
    """Package :class:`openai_moderation`. Never on a GPU: the work happens at OpenAI."""
    return function(
        name=cfg.function("openai_moderation"),
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=moderation_schema(),
        pip=openai_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=False,
    )(openai_moderation)


def moderation_initialization(*, model: str = "") -> dict[str, Any]:
    """Initialization values for a binding; empty means the module defaults."""
    return {"model": model} if model else {}
