# Video example — chunking one row into many

The Geneva version of this example had three stages:

1. **Ingest** — download a video (or reference one in S3 / the OpenVid Lance dataset).
2. **Chunk** — a `@geneva.chunker` UDTF split each video into N clips
   (`chunk_id, start_sec, end_sec, clip_bytes, frame`) through
   `create_udtf_view(...).refresh(...)`.
3. **Frame features** — scalar UDFs over the clip's `frame` image: CLIP embedding,
   BLIP caption, OpenPose skeleton.

Feature Engineering V2 M1 had no table function: a registered Function returned
exactly one value (or one struct) per input row, so stage 2 had no equivalent
and stage 3 had no clips table to bind to. The example shipped with zero steps.

## What changed

lancedb 0.41 lets a registered Function sit in a **view's `FROM` position**,
where it yields **one row per element it returns**:

```
SELECT columns
FROM [ns.]table [, function(args) AS alias | , UNNEST(column) AS alias]
[WHERE predicate] [GROUP BY expr, ...] [LIMIT n]
```

That is the chunker primitive, and it needs no new decorator: the chunker is an
ordinary `@udf` with a `list<struct>` output, registered the same way as every
other Function here. Two things follow.

- **The result is an ordinary table** — it appears in `table_names` and accepts
  Function columns of its own, which is what the frame stages need.
- `UNNEST(col)` is the second route to a fan-out, when the list column already
  exists on the table rather than being produced by a Function.

`fe_examples/core/views.py` wraps this: `expanded_view_sql()` builds the DDL
(pure, so the grammar is pinned by unit tests) and `create_expanded_view()`
registers the Function, issues the statement, and falls back from
`CREATE MATERIALIZED VIEW` to `CREATE VIEW` if the server refuses the
materialized form.

## The steps

| Step | Produces | How |
|---|---|---|
| `ingest-videos` | `videos`: `video_id`, `video` | One row per file under `--video-dir`, one fragment each. Plain `binary`, so the chunker's input matches the images example's `image` column. |
| `chunk-videos` | `video_clips`: one row **per clip** | Registers `video_clips` (PyAV) returning `list<struct{chunk_id, start_sec, end_sec, clip_bytes, frame}>`, then expands `videos` through it in `FROM` position. |
| `frame-embed` | `frame_embedding` on the clips table | Binds the *same* OpenCLIP Function the images example registers to the clips table's `frame` column. |

Run them in order:

```bash
uv run ingest-videos --video-dir ./data/videos && uv run chunk-videos && uv run frame-embed
```

The chunker follows the repo's Function rules unchanged: every decode path
degrades to "this video produced no clips" rather than raising, because a
raising row still fails the whole refresh job. A video that cannot be decoded
simply contributes no rows to the view.

## Not done yet

**Nothing here has run against the alpha cluster.** Three things need a real
run: whether `CREATE MATERIALIZED VIEW` is accepted remotely (the native library
carries a "materialized views are supported only on local databases" string that
contradicts the async helper's docstring, which is why the fallback exists); the
exact projection spelling for a produced element (this repo writes
`alias.field`); and whether binding a Function column to a materialized view
behaves like binding to a base table.

`frame-caption` (BLIP) and `frame-openpose` (`controlnet-aux`) are deliberately
left out — they are the same binding pattern as `frame-embed` and prove nothing
new. Geneva's three byte-source variants (inline bytes, Lance blob via
`take_blobs`, an S3 URI opened on the worker) are also still to do; 0.41's
`BlobReader` streaming inputs and Secrets are what they would now be built on.
The stream-copy remux and downscaled frame choices from the Geneva chunker are
still worth adopting, since they bound per-row payload size.
