"""Function: bulk OpenAI embeddings with exact token counts, rate limited across instances.

The bulk counterpart of :mod:`~fe_examples.examples.openai_api.embedding`,
built to embed tens of thousands of rows in one refresh without tripping
OpenAI's rate limits:

* **Exact tokens.** Each row is tokenized once with tiktoken (``cl100k_base``,
  the encoding of ``text-embedding-3-*``). The count becomes the
  ``token_count`` column, and the token IDs themselves are sent, so the
  request size is exact and truncation to 8191 tokens is exact too.
* **Packed requests.** A batch is split into as few requests as the endpoint
  allows: at most 2048 inputs and 300,000 tokens each, and never more than
  this instance may send in one minute.
* **Rate limits across instances.** Every worker instance runs its own
  limiter. Until OpenAI answers, an instance holds to a fixed share,
  ``HEADROOM / instances`` of the account's tokens and requests per minute
  (``instances`` is planned by the client from the cluster's size). OpenAI's
  ``x-ratelimit-*`` response headers report the org's remaining tokens and
  requests, so once one arrives the instance models OpenAI's bucket instead:
  the reported remainder, refilled at the limit per minute since, less what
  this instance has sent. It sends whenever a request takes at most
  ``1 / instances`` of that headroom above the ``1 - HEADROOM`` reserve.
  A lone instance can then use the whole limit, while ``instances`` busy ones
  cannot all claim the same headroom at once. (A fixed share alone held a lone
  instance to ``1 / instances`` of the limit: 75% of call time waiting on a
  10k run.) With ``tpm`` set below the account's limit, the fixed share stays,
  since OpenAI's count covers the whole org. A 429 or 5xx is retried here,
  honouring ``retry-after``; the SDK's own retries are off so every retry is
  counted.
* **Per-batch diagnostics.** Each output row also carries its batch's
  identity, timing, token and request counts, retries and the rate-limit
  state seen, so a run can be reported after the fact with a ``GROUP BY
  batch_id``.

Error handling follows AUTHORING §3c: NULL or blank input is the zero vector
with ``embed_status="empty"``; a row the API rejects on its own is the zero
vector with ``"rejected"`` (found by bisecting the request); a request-level
400 or an account problem raises; so do 429s and 5xxs that outlast the
retries, which leaves the rows NULL for the next refresh.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from lancedb import function

from fe_examples.core.functions import DEFAULT_WORKER_ENV, WORKER_SCRATCH
from fe_examples.core.package_specs import openai_bulk_pip
from fe_examples.core.types import input_schema, nullable_input, struct_out, vector

MODEL = "text-embedding-3-small"
DIM = 1536
ENCODING = "cl100k_base"
MAX_INPUTS = 2048  # inputs per request (endpoint limit)
MAX_REQUEST_TOKENS = 300_000  # tokens summed over one request's inputs (endpoint limit)
MAX_INPUT_TOKENS = 8191  # tokens per input (model limit)
DEFAULT_TPM = 1_000_000  # assumed until x-ratelimit-limit-tokens is seen
DEFAULT_RPM = 3_000  # assumed until x-ratelimit-limit-requests is seen
HEADROOM = 0.85  # share of the account limit this job plans to use
MAX_CONCURRENCY = 4  # requests in flight per instance
MAX_RETRIES = 8  # per request, for 429 / 5xx / connection errors
BACKOFF_S = 1.0
MAX_BACKOFF_S = 60.0
MAX_WAIT_S = 60.0  # longest single limiter sleep
TOKENIZER_THREADS = 2
TIMEOUT_S = 120.0

# The diagnostic columns every row carries, in output order after the three
# data columns. Kept in one place so the client schema and the body agree.
BATCH_FIELDS = (
    ("batch_id", "string"),
    ("batch_started_ms", "int64"),
    ("batch_ms", "int32"),
    ("batch_api_ms", "int32"),
    ("batch_wait_ms", "int32"),
    ("batch_rows", "int32"),
    ("batch_tokens", "int64"),
    ("batch_requests", "int32"),
    ("batch_retries", "int32"),
    ("rl_limit_tpm", "int64"),
    ("rl_min_remaining_tokens", "int64"),
)


class openai_bulk_embedding:
    """Embeddings plus ``token_count``, status and per-batch diagnostics for each row."""

    def __init__(
        self,
        model: str = "",
        instances: int = 0,
        tpm: int = 0,
        rpm: int = 0,
        max_concurrency: int = 0,
        dim: int = DIM,
    ):
        self.dim = dim
        self.model = model or MODEL
        self.instances = max(int(instances or 0), 1)
        self.tpm = int(tpm or 0)  # 0 = learn from the headers
        self.rpm = int(rpm or 0)
        self.max_concurrency = int(max_concurrency or 0) or MAX_CONCURRENCY
        self._client = None
        self._enc = None
        self._lock: Any = None
        self._tokens = 0.0  # bucket levels
        self._requests = 0.0
        self._refilled_at = 0.0
        self._limit_tpm = 0  # learned from x-ratelimit-limit-*
        self._limit_rpm = 0
        self._remaining = -1  # last org-wide remaining tokens seen; -1 = none
        self._remaining_requests = -1
        self._observed_at = 0.0  # monotonic time of that header
        self._sent_since = 0  # tokens this instance sent since that header
        self._requests_since = 0
        self._seq = 0
        self._rejected_streak = 0
        self._stats: dict = {}
        self._identity = ""

    # --- setup -------------------------------------------------------------

    def _load(self):
        if self._client is None:
            import openai  # the key arrives as OPENAI_API_KEY through the Secret

            # max_retries=0: retries happen in _post, where they are counted.
            self._client = openai.OpenAI(max_retries=0, timeout=TIMEOUT_S)
        return self._client

    def _encoding(self):
        if self._enc is None:
            try:
                import tiktoken  # ty: ignore[unresolved-import] - a worker pin only

                self._enc = tiktoken.get_encoding(ENCODING)
            except Exception as exc:  # noqa: BLE001 - any failure here has one fix
                raise RuntimeError(
                    f"tiktoken could not load {ENCODING} ({type(exc).__name__}). "
                    "The worker downloads it on first use into TIKTOKEN_CACHE_DIR, "
                    "so it needs egress to openaipublic.blob.core.windows.net. "
                    "Nothing was sent to OpenAI; the rows stay NULL."
                ) from None
        return self._enc

    def _setup(self) -> None:
        """Per-instance state the first call needs: the lock, the buckets, an identity."""
        if self._lock is not None:
            return
        import os
        import socket
        import threading
        import time
        import uuid

        self._lock = threading.Lock()
        self._tokens = self._capacity_tokens()
        self._requests = self._capacity_requests()
        self._refilled_at = time.monotonic()
        # Every executor process runs in its own sandbox, where its pid is 1:
        # the random suffix keeps two processes on one worker apart.
        self._identity = f"{socket.gethostname()}/{os.getpid()}-{uuid.uuid4().hex[:6]}"

    # --- limits ------------------------------------------------------------

    def _account_tpm(self) -> int:
        """The account's tokens per minute: the learned limit, capped by ``tpm`` if set."""
        if self.tpm and self._limit_tpm:
            return min(self.tpm, self._limit_tpm)
        return self.tpm or self._limit_tpm or DEFAULT_TPM

    def _account_rpm(self) -> int:
        if self.rpm and self._limit_rpm:
            return min(self.rpm, self._limit_rpm)
        return self.rpm or self._limit_rpm or DEFAULT_RPM

    def _capacity_tokens(self) -> float:
        """This instance's share per minute, never below one full input."""
        share = self._account_tpm() * HEADROOM / self.instances
        return max(share, float(MAX_INPUT_TOKENS))

    def _capacity_requests(self) -> float:
        return max(self._account_rpm() * HEADROOM / self.instances, 1.0)

    def _request_cap(self) -> int:
        """The most tokens one request may carry: the endpoint limit or the share."""
        return int(min(float(MAX_REQUEST_TOKENS), self._capacity_tokens()))

    def _refill(self, now: float) -> None:
        elapsed = max(now - self._refilled_at, 0.0)
        cap_t, cap_r = self._capacity_tokens(), self._capacity_requests()
        self._tokens = min(cap_t, self._tokens + elapsed * cap_t / 60.0)
        self._requests = min(cap_r, self._requests + elapsed * cap_r / 60.0)
        self._refilled_at = now

    def _follows_headers(self) -> bool:
        """Model OpenAI's bucket once a header arrived, unless ``tpm``/``rpm`` cap below it.

        The org-wide model knows only OpenAI's limits, so a cap of the user's
        under them keeps the fixed share, which honours both caps.
        """
        if self._remaining < 0 or self._limit_tpm <= 0:
            return False
        if self.tpm and self.tpm < self._limit_tpm:
            return False
        return not (self.rpm and (self._limit_rpm <= 0 or self.rpm < self._limit_rpm))

    @staticmethod
    def _bucket_wait(limit, remaining, since, used, claim, elapsed) -> float:
        """Seconds until ``claim`` fits in OpenAI's bucket of ``limit`` per minute.

        The bucket held ``remaining`` ``elapsed`` seconds ago and refills at
        ``limit`` per minute; ``used`` is what this instance took since. A
        claim fits while what is left stays above the ``1 - HEADROOM`` reserve.
        """
        rate = limit / 60.0
        # Drained by what this instance sent, refilled since, never above full.
        level = min(float(limit), remaining - since + elapsed * rate)
        reserve = limit * (1.0 - HEADROOM)
        # A claim larger than the whole headroom waits for a full bucket only;
        # the tolerance stops float rounding from leaving a need no refill
        # can meet, since the level is capped at the limit.
        need = min(claim, limit - reserve) - (level - reserve)
        return need / rate if need > limit * 1e-9 else 0.0

    def _org_wait(self, tokens: int, now: float) -> float:
        """Seconds until ``tokens`` is at most ``1 / instances`` of OpenAI's headroom."""
        elapsed = max(now - self._observed_at, 0.0)
        wait = self._bucket_wait(
            self._limit_tpm,
            self._remaining,
            self._sent_since,
            tokens,
            tokens * self.instances,
            elapsed,
        )
        if self._remaining_requests >= 0 and self._limit_rpm > 0:
            wait = max(
                wait,
                self._bucket_wait(
                    self._limit_rpm,
                    self._remaining_requests,
                    self._requests_since,
                    1,
                    self.instances,
                    elapsed,
                ),
            )
        return wait

    def _acquire(self, tokens: int) -> float:
        """Block until this instance may send ``tokens``; return the seconds waited.

        Follows OpenAI's org-wide headroom once a header has arrived (see the
        module docstring), else the fixed per-instance share. A request packed
        before a lower limit was learned can exceed the share's bucket; it goes
        out once the bucket is full and leaves it in debt, rather than waiting
        forever.
        """
        import time

        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                self._refill(now)
                if self._follows_headers():
                    delay = self._org_wait(tokens, now)
                else:
                    cap_t, cap_r = self._capacity_tokens(), self._capacity_requests()
                    need_t = (min(tokens, cap_t) - self._tokens) * 60.0 / cap_t
                    need_r = (1.0 - self._requests) * 60.0 / cap_r
                    delay = max(need_t, need_r)
                if delay <= 0:
                    self._tokens -= tokens
                    self._requests -= 1.0
                    self._sent_since += tokens
                    self._requests_since += 1
                    return waited
            delay = min(max(delay, 0.05), MAX_WAIT_S)
            time.sleep(delay)
            waited += delay

    @staticmethod
    def _duration_s(text: str) -> float:
        """``"6m0s"``, ``"1.5s"``, ``"20ms"`` → seconds (0 when unreadable)."""
        import re

        total = 0.0
        for amount, unit in re.findall(r"([0-9]*\.?[0-9]+)(ms|h|m|s)", str(text or "")):
            scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
            total += float(amount) * scale
        return total

    def _observe(self, headers: Any) -> None:
        """Fold one response's ``x-ratelimit-*`` headers into the limiter."""
        import time

        if headers is None:
            return

        limit_t = self._header_int(headers, "x-ratelimit-limit-tokens")
        limit_r = self._header_int(headers, "x-ratelimit-limit-requests")
        remaining = self._header_int(headers, "x-ratelimit-remaining-tokens")
        remaining_r = self._header_int(headers, "x-ratelimit-remaining-requests")
        with self._lock:
            if limit_t > 0:
                self._limit_tpm = limit_t
                self._stats["limit_tpm"] = limit_t
            if limit_r > 0:
                self._limit_rpm = limit_r
            if remaining >= 0:
                self._remaining = remaining
                self._remaining_requests = remaining_r
                self._observed_at = time.monotonic()
                self._sent_since = 0
                self._requests_since = 0
                low = self._stats.get("min_remaining", -1)
                self._stats["min_remaining"] = (
                    remaining if low < 0 else min(low, remaining)
                )

    @staticmethod
    def _header_int(headers: Any, name: str) -> int:
        value = headers.get(name) if headers is not None else None
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return -1

    def _retry_delay(self, exc: Exception, attempt: int) -> float:
        """``retry-after-ms`` / ``retry-after`` when OpenAI sends one, else backoff with jitter."""
        import random

        headers = getattr(getattr(exc, "response", None), "headers", None)
        if headers is not None:
            ms = self._header_int(headers, "retry-after-ms")
            if ms > 0:
                return min(ms / 1000.0, MAX_BACKOFF_S)
            seconds = self._header_int(headers, "retry-after")
            if seconds > 0:
                return min(float(seconds), MAX_BACKOFF_S)
            reset = self._duration_s(headers.get("x-ratelimit-reset-tokens") or "")
            if reset > 0:
                return min(reset, MAX_BACKOFF_S)
        ceiling = min(BACKOFF_S * (2**attempt), MAX_BACKOFF_S)
        return random.uniform(ceiling / 2, ceiling)  # noqa: S311 - jitter, not crypto

    # --- errors (as in openai_embedding) -----------------------------------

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
        """A 400 naming a request parameter (model, dimensions), not the row."""
        param = str(getattr(exc, "param", None) or "")
        if param and not param.startswith("input"):
            status = getattr(exc, "status_code", None)
            code = getattr(exc, "code", None)
            raise RuntimeError(
                f"OpenAI refused the request's {param!r}: HTTP {status} "
                f"({code or '-'}). Every row would be refused the same way."
            ) from None

    def _check_batch(self, rejected: int, sent: int) -> None:
        """Rejections with no success in between point at the request, not the rows."""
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

    # --- requests ----------------------------------------------------------

    def _count(self, key: str, amount: float) -> None:
        with self._lock:
            self._stats[key] = self._stats.get(key, 0) + amount

    def _post(self, ids: list) -> list:
        """One request for token arrays ``ids``, retried on 429 / 5xx; vectors by input."""
        import time

        import openai

        tokens = sum(len(i) for i in ids)
        self._count("wait_s", self._acquire(tokens))
        for attempt in range(MAX_RETRIES + 1):
            started = time.monotonic()
            try:
                raw = self._load().embeddings.with_raw_response.create(
                    model=self.model, input=ids, dimensions=self.dim
                )
            except openai.RateLimitError as exc:
                self._check_account(exc)  # insufficient_quota is a 429 too
                self._observe(getattr(getattr(exc, "response", None), "headers", None))
                retry = exc
            except (openai.InternalServerError, openai.APIConnectionError) as exc:
                retry = exc
            else:
                self._count("api_s", time.monotonic() - started)
                self._count("requests", 1)
                self._count("tokens", tokens)
                self._observe(getattr(raw, "headers", None))
                return self._vectors(raw.parse(), len(ids))
            self._count("api_s", time.monotonic() - started)
            if attempt == MAX_RETRIES:
                status = getattr(retry, "status_code", None)
                raise RuntimeError(
                    f"OpenAI kept failing with {type(retry).__name__} (HTTP "
                    f"{status or '-'}) after {MAX_RETRIES} retries; the rows stay "
                    "NULL. Lower --tpm, or wait, and run openai-bulk-embed again: it "
                    "starts from a fresh copy, so every row is sent (and billed) again."
                ) from None
            self._count("retries", 1)
            delay = self._retry_delay(retry, attempt)
            self._count("wait_s", delay)
            time.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _vectors(out: Any, expected: int) -> list:
        vectors: list = [None] * expected
        for item in out.data:
            vectors[item.index] = [float(x) for x in item.embedding]
        missing = sum(v is None for v in vectors)
        if missing:
            # Not a rejection: zeros would be permanent. Fail, so the rows stay NULL.
            raise RuntimeError(
                f"OpenAI returned {expected - missing} embeddings for {expected} inputs"
            )
        return vectors

    def _embed_chunk(self, ids: list) -> list:
        """Vectors for ``ids``; ``None`` for an input the API rejects on its own.

        A 400 about the input bisects the request, so one bad row costs a few
        extra requests rather than one per row.
        """
        import openai

        try:
            return self._post(ids)
        except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
            self._check_request(exc)
            if len(ids) == 1:
                return [None]
            middle = len(ids) // 2
            return self._embed_chunk(ids[:middle]) + self._embed_chunk(ids[middle:])
        except openai.APIStatusError as exc:
            self._check_account(exc)
            raise

    def _pack(self, todo: list) -> list:
        """Split ``(position, ids)`` pairs into requests by input count and token total."""
        cap = self._request_cap()
        chunks, current, size = [], [], 0
        for item in todo:
            n = len(item[1])
            if current and (len(current) >= MAX_INPUTS or size + n > cap):
                chunks.append(current)
                current, size = [], 0
            current.append(item)
            size += n
        if current:
            chunks.append(current)
        return chunks

    # --- the batch ---------------------------------------------------------

    def _type(self) -> pa.DataType:
        fields = [
            pa.field(
                "embedding",
                pa.list_(pa.field("item", pa.float32(), nullable=False), self.dim),
                nullable=False,
            ),
            pa.field("token_count", pa.int32(), nullable=False),
            pa.field("embed_status", pa.string(), nullable=False),
        ]
        for name, kind in BATCH_FIELDS:
            fields.append(pa.field(name, pa.type_for_alias(kind), nullable=False))
        return pa.struct(fields)

    def __call__(self, text: pa.Array) -> pa.Array:
        import time
        from concurrent.futures import ThreadPoolExecutor

        self._setup()
        started_wall = int(time.time() * 1000)
        started = time.monotonic()
        self._seq += 1
        self._stats = {}
        n = len(text)
        vectors: list = [None] * n
        counts = [0] * n
        statuses = ["empty"] * n
        positions, texts = [], []
        for position, value in enumerate(text):
            raw = value.as_py()
            if raw is not None and str(raw).strip():
                positions.append(position)
                texts.append(str(raw))
        todo = []
        if texts:
            encoded = self._encoding().encode_ordinary_batch(
                texts, num_threads=TOKENIZER_THREADS
            )
            for position, ids in zip(positions, encoded, strict=True):
                counts[position] = len(ids)
                if len(ids) > MAX_INPUT_TOKENS:
                    statuses[position] = "truncated"
                    ids = ids[:MAX_INPUT_TOKENS]
                else:
                    statuses[position] = "ok"
                todo.append((position, list(ids)))
        chunks = self._pack(todo)
        if chunks:
            workers = min(self.max_concurrency, len(chunks))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self._embed_chunk, [ids for _, ids in chunk])
                    for chunk in chunks
                ]
                try:
                    for chunk, future in zip(chunks, futures, strict=True):
                        for (position, _), vec in zip(
                            chunk, future.result(), strict=True
                        ):
                            if vec is None:
                                statuses[position] = "rejected"
                            else:
                                vectors[position] = vec
                except BaseException:
                    # The first failure fails the job: cancel what is still
                    # queued, or the pool sends (and bills) every request first.
                    for future in futures:
                        future.cancel()
                    raise
        self._check_batch(sum(s == "rejected" for s in statuses), len(todo))
        stats = self._stats
        batch = {
            "batch_id": f"{self._identity}/{self._seq}",
            "batch_started_ms": started_wall,
            "batch_ms": int((time.monotonic() - started) * 1000),
            "batch_api_ms": int(stats.get("api_s", 0.0) * 1000),
            "batch_wait_ms": int(stats.get("wait_s", 0.0) * 1000),
            "batch_rows": n,
            "batch_tokens": int(stats.get("tokens", 0)),
            "batch_requests": int(stats.get("requests", 0)),
            "batch_retries": int(stats.get("retries", 0)),
            "rl_limit_tpm": int(stats.get("limit_tpm", self._limit_tpm)),
            "rl_min_remaining_tokens": int(stats.get("min_remaining", -1)),
        }
        zero = [0.0] * self.dim
        rows = []
        for position in range(n):
            row = {
                "embedding": vectors[position]
                if vectors[position] is not None
                else zero,
                "token_count": counts[position],
                "embed_status": statuses[position],
            }
            row.update(batch)
            rows.append(row)
        return pa.array(rows, type=self._type())

    def close(self) -> None:
        self._client = None
        self._enc = None


def bulk_embedding_schema(dim: int = 0) -> pa.Schema:
    """The output schema, from the same ``BATCH_FIELDS`` the body writes."""
    return struct_out(
        embedding=vector("embedding", int(dim) or DIM),
        token_count=pa.int32(),
        embed_status=pa.string(),
        **{name: pa.type_for_alias(kind) for name, kind in BATCH_FIELDS},
    )


BULK_OUTPUT_COLUMNS: tuple[str, ...] = (
    "embedding",
    "token_count",
    "embed_status",
    *(name for name, _ in BATCH_FIELDS),
)


def build_openai_bulk_embedding_udf(cfg: Any, *, dim: int = 0):
    """Package :class:`openai_bulk_embedding`; ``dim`` changes the output schema."""
    width = int(dim) or DIM
    return function(
        name=cfg.function("openai_bulk_embedding"),
        init={"dim": width},
        input_schema=input_schema(nullable_input("text", pa.string())),
        output_schema=bulk_embedding_schema(width),
        pip=openai_bulk_pip(),
        env={
            **DEFAULT_WORKER_ENV,
            "TIKTOKEN_CACHE_DIR": f"{WORKER_SCRATCH}/tiktoken_cache",
        },
        gpu=False,
    )(openai_bulk_embedding)


def bulk_embedding_initialization(
    *,
    model: str = "",
    instances: int = 0,
    tpm: int = 0,
    rpm: int = 0,
    max_concurrency: int = 0,
) -> dict[str, Any]:
    """Initialization values for a binding; zero or blank means the module default."""
    values: dict[str, Any] = {}
    if model:
        values["model"] = model
    for key, value in (
        ("instances", instances),
        ("tpm", tpm),
        ("rpm", rpm),
        ("max_concurrency", max_concurrency),
    ):
        if value:
            values[key] = int(value)
    return values
