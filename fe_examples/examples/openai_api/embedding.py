"""Function: OpenAI embeddings, a hosted alternative to the MiniLM Function.

The default model is ``text-embedding-3-small`` with 1536 dimensions. Each
version fixes the width of both the API request and the output vector.
Each column can choose its model.

A batch is sent in chunks that respect the endpoint's limits (2048 inputs and
300,000 tokens per request). NULL, blank and rejected rows get the zero vector
(AUTHORING §3c); an account problem raises at once and names ``openai-setup``;
anything else raises, so the rows stay NULL for the next refresh.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV
from fe_examples.core.package_specs import openai_pip
from fe_examples.core.types import input_schema, nullable_input, vector

MODEL = "text-embedding-3-small"
DIM = 1536
MAX_CHARS = 24_000  # under 8192 tokens for ordinary text, without a tokenizer
BATCH_ROWS = 512
BATCH_CHARS = 600_000  # about 150,000 tokens, half the per-request limit
MAX_RETRIES = 5
TIMEOUT_S = 120.0


class openai_embedding:
    """Embeddings; zeros for NULL, blank or rejected input."""

    def __init__(self, model: str = "", max_retries: int = 0, dim: int = DIM):
        self.dim = dim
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

    @staticmethod
    def _chunks(todo: list) -> list:
        """Split ``(position, text)`` pairs by count and by total size."""
        chunks, current, size = [], [], 0
        for item in todo:
            if current and (
                len(current) >= BATCH_ROWS or size + len(item[1]) > BATCH_CHARS
            ):
                chunks.append(current)
                current, size = [], 0
            current.append(item)
            size += len(item[1])
        if current:
            chunks.append(current)
        return chunks

    def _embed(self, texts: list) -> list:
        out = self._load().embeddings.create(
            model=self.model, input=texts, dimensions=self.dim
        )
        vectors: list = [None] * len(texts)
        for item in out.data:
            vectors[item.index] = [float(x) for x in item.embedding]
        missing = sum(v is None for v in vectors)
        if missing:
            # Not a rejection: zeros would be permanent. Fail, so the rows stay NULL.
            raise RuntimeError(
                f"OpenAI returned {len(texts) - missing} embeddings for {len(texts)} inputs"
            )
        return vectors

    def __call__(self, text: pa.Array) -> pa.Array:
        import openai

        rows: list = [[0.0] * self.dim for _ in range(len(text))]
        todo = []
        for position, value in enumerate(text):
            raw = value.as_py()
            if raw is not None and str(raw).strip():
                todo.append((position, str(raw)[:MAX_CHARS]))
        rejected = 0
        for chunk in self._chunks(todo):
            texts = [t for _, t in chunk]
            try:
                vectors = self._embed(texts)
            except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
                self._check_request(exc)
                # One input in the chunk was refused: ask singly, so only it stays zero.
                vectors = []
                for t in texts:
                    try:
                        vectors.append(self._embed([t])[0])
                    except (
                        openai.BadRequestError,
                        openai.UnprocessableEntityError,
                    ) as single:
                        self._check_request(single)
                        vectors.append(None)
                    except openai.APIStatusError as single:
                        # Raised inside the handler above, so its sibling
                        # below never sees it: check the account here too.
                        self._check_account(single)
                        raise
            except openai.APIStatusError as exc:
                self._check_account(exc)
                raise
            for (position, _), vec in zip(chunk, vectors, strict=True):
                if vec is None:
                    rejected += 1
                else:
                    rows[position] = vec
        self._check_batch(rejected, len(todo))
        return pa.array(
            rows,
            type=pa.list_(pa.field("item", pa.float32(), nullable=False), self.dim),
        )

    def close(self) -> None:
        self._client = None


def build_openai_embedding_udf(cfg: Any, *, dim: int = 0):
    """Package :class:`openai_embedding`; ``dim`` changes the output schema."""
    width = int(dim) or DIM
    return function(
        name=cfg.function("openai_embedding"),
        init={"dim": width},
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=vector("embedding", width),
        pip=openai_pip(),
        env=DEFAULT_WORKER_ENV,
        gpu=False,
    )(openai_embedding)


def embedding_initialization(*, model: str = "") -> dict[str, Any]:
    """Initialization values for a binding; empty means the module defaults."""
    return {"model": model} if model else {}


def encode_query(text: str, *, model: str = "", dim: int = 0) -> list[float]:
    """Client-side query embedding for ``--query-text`` (the ``[openai]`` extra + ``OPENAI_API_KEY``)."""
    import openai

    out = openai.OpenAI().embeddings.create(
        model=model or MODEL, input=[text], dimensions=int(dim) or DIM
    )
    return [float(x) for x in out.data[0].embedding]
