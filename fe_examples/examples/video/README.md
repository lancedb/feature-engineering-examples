# Video example — deferred to M2

The Geneva version of this example had three stages:

1. **Ingest** — download a video (or reference one in S3 / the OpenVid Lance dataset).
2. **Chunk** — a `@geneva.chunker` UDTF split each video into N clips
   (`chunk_id, start_sec, end_sec, clip_bytes, frame`) through
   `create_udtf_view(...).refresh(...)`.
3. **Frame features** — scalar UDFs over the clip's `frame` JPEG: CLIP embedding,
   BLIP caption, OpenPose skeleton.

Feature Engineering V2 M1 has no table function: a registered Function returns
exactly one value (or one struct) per input row, and materialized views are
SQL projections. Stage 2 therefore has no equivalent yet, and without a clips
table stage 3 has nothing to bind to.

What ports as-is once chunking exists: `fe_examples/examples/_shared/clip.py`
and `_shared/blip.py` are already the scalar frame Functions (they take
`image: bytes`); OpenPose would follow the same pattern with
`controlnet-aux` in its pip list. The stream-copy remux and 512px JPEG frame
choices from the Geneva chunker are worth keeping when the UDTF lands, since
they bound per-row payload size.
