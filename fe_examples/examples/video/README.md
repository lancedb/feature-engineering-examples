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
ordinary `@function` with a `list<struct>` output, registered the same way as every
other Function here. Two things follow.

- **The result is a table you can query and search** — it appears in
  `table_names`. It takes no Function columns of its own, though: server 1.17
  refuses them on a materialized view ("include the Function call in the view's
  SELECT query instead"). So the frame stages are views over it with the
  Function call in their SELECT.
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
| `ingest-videos` | `videos`: `video_id`, `video` | One row per file under `--video-dir`, one fragment each. `video` is a **Blob V2** column — see "Budgets" below. |
| `chunk-videos` | `video_clips`: one row **per clip** | Registers `video_clips` (PyAV) returning `list<struct{chunk_id, start_sec, end_sec, clip_bytes, frame}>`, then expands `videos` through it in `FROM` position. |
| `frame-embed` | `video_frames`: one row per clip, with `frame_embedding` | A second materialized view over `video_clips` whose SELECT calls the *same* OpenCLIP Function the images example binds as a column: `clip_image_embedding(frame) AS frame_embedding`. |

Run them in order:

```bash
uv run ingest-videos --video-dir ./data/videos && uv run chunk-videos && uv run frame-embed
```

Neither view has a replace, so a step whose view exists leaves it alone and says
so. To rebuild with other options, delete the views newest first, since
`video_frames` is built from `video_clips`:

```bash
uv run delete-table fe_examples_video_frames
uv run delete-table fe_examples_video_clips
```

What the server does when a view's source is dropped first is untested.

The chunker follows the repo's Function rules unchanged: every decode path
degrades to "this video produced no clips" rather than raising, because a
raising row still fails the whole refresh job. A video that cannot be decoded
simply contributes no rows to the view.

## Budgets — why a real video needs a blob column

A Function input row has a budget of about 133 MB, and the first version of
this example put the whole file in one. A 619 MB 1080p source failed before the
body ever ran:

```
resource_exhausted: Function 'fe_examples$video_clips' single input row exceeds
budget after compaction: row_offset=0, rows=1, observed_bytes=619091704,
budget_bytes=139586437
```

Both halves of the row are now bounded.

**Input** — `video` is a Blob V2 column (`blob_column` / `blob_values` in
`core/types.py`) and the Function's parameter is annotated `BlobReader`, which
the packager turns into `blob_access="reader"`. The row carries a descriptor;
the body opens the reader with PyAV and pulls only the ranges it decodes. That
is also why the decode is a single forward `groupby` pass over the frames
rather than a seek per clip: a reader re-fetches whatever it has already passed.
On the 619 MB source it reads ~325 MB — the first `MAX_CLIPS × CLIP_SECONDS` of
the file — and never holds more than a buffer of it.

**Output** — the fan-out multiplies the payload, and a stream-copy remux of
1080p would hand back ~240 MB for 20 clips. Each clip is re-encoded at
`CLIP_WIDTH` (640) and `CLIP_BITRATE` (800 kbit/s), and its start frame is a
PNG at the same width: 20 clips come to ~14 MB.

`MAX_CLIPS` and `CLIP_SECONDS` are the knobs (`--max-clips`, `--clip-seconds`);
both are baked into the Function as literals, so each combination is its own
content-addressed version.

## Cluster runs, and what is left

`ingest-videos` and `chunk-videos` **have now run against the alpha cluster**
(2026-10-28, lancedb 0.41.0b15), which settled four of the open questions:

- `create_table` accepts a Blob V2 column remotely. The REST schema returns the
  storage struct with `ARROW:extension:name = lance.blob.v2` in *field
  metadata* rather than a reconstructed extension type — `is_blob_v2_field`
  covers both, but anything comparing `field.type` will not see a blob.
- A `blob_access="reader"` input binds in `FROM` position. The Function
  registers as `video_clips(video: blob_v2?)` and the view builds from it.
- `CREATE MATERIALIZED VIEW` is accepted remotely — the plain-`VIEW` fallback
  never fired.
- `alias.field` is the right projection spelling for a produced element.

The run expanded 2 videos into **33 clips in 223s** (20 + 13, the same counts
the local harness predicts), with no empty `clip_bytes` or `frame`: 9.5 MB of
clips and 4.9 MB of frames from the 619 MB source, and a sampled clip decodes
as a 640x360 / 120-frame / 5.00s MP4.

Settled since (2026-12-10, server 1.17.0-beta.0): a materialized view refuses
Function columns. `frame-embed` used to bind one to `video_clips` and got
`400 Cannot add Function columns to a materialized view; include the Function
call in the view's SELECT query instead`. It now creates `video_frames` with the
call in its SELECT, and that ran end to end the same day: 33 clips in, 33 rows
out, every `frame_embedding` filled and unit length, on a GPU worker. The server
runs the statement as one SQL job that creates the view and then does a full
`REFRESH MATERIALIZED VIEW`. An earlier attempt failed to start because no GPU
node was free within 300 s (`unable_to_start`). It left no view behind, so
running the step again was enough. A SQL call passes no initialization values,
so `--model-name`/`--pretrained` are baked into a Function version of their own,
as `--clip-seconds` is for the chunker.

`frame-caption` (BLIP) and `frame-openpose` (`controlnet-aux`) are deliberately
left out — they are the same pattern as `frame-embed` and prove nothing new.

Of Geneva's three byte-source variants, the Lance-blob one is what this example
now does (0.41's `BlobReader` rather than `take_blobs`). Inline bytes is what it
used to do and what the budget rules out for real files. The third — an S3 URI
opened on the worker — is still to do, and Secrets are what it would be built
on. Blob V2 also stores a `uri` + `position`/`size` instead of inline `data`,
which is the same idea without the Function having to know about S3.
