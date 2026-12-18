"""Audio round-trip pipeline: text -> MMS-TTS speech -> Whisper transcript -> .wav.

Seed a table of text prompts, synthesize speech with a transformers-native
MMS-TTS Function, snapshot the waveform into a plain table, transcribe it
back to text with a Whisper Function, and export the waveforms to ``.wav``
files. The snapshot dates from when a Function could not read another
Function's output column; server 1.17 allows that, and the step is kept.

Order: **ingest-audio -> synthesize-audio -> snapshot-audio -> transcribe-audio
-> export-audio** (``transcribe-audio`` runs the snapshot itself when needed).
"""

from __future__ import annotations

from fe_examples.core.spec import COMMON_HELP, Example, Step, params_from_signature
from fe_examples.examples.audio import export, ingest, snapshot, synthesize, transcribe

_HELP = COMMON_HELP | {
    "out_dir": "Directory to write .wav files into (one <id>.wav per row).",
    "limit": "Max rows to export (0 = all).",
    "snapshot": "Run snapshot-audio first when the WAV table does not exist yet.",
    "model_id": "HF checkpoint the Function loads on the worker (blank = module default).",
}

INGEST = Step(
    key="ingest-audio",
    label="Ingest prompts",
    title="Ingest text prompts",
    description=(
        "Seed an `audio` table with `id` + `text` prompts — the phrases the "
        "synthesize step turns into speech. No external media is needed."
    ),
    run=ingest.run,
    tables=(ingest.TABLE,),
    params=params_from_signature(ingest.run, help=_HELP),
)

SYNTHESIZE = Step(
    key="synthesize-audio",
    label="Synthesize",
    title="MMS-TTS speech synthesis",
    description=(
        "Register the MMS-TTS Function (facebook/mms-tts-eng, torch on the "
        "worker) and fill an `audio` waveform column (list<float32> at 16 kHz — "
        "the rate is a documented constant, since Function outputs carry no "
        "field metadata) from `text`. The model auto-downloads on first run."
    ),
    run=synthesize.run,
    gpu=True,
    requires="run ingest-audio first",
    tables=(ingest.TABLE,),
    params=params_from_signature(synthesize.run, help=_HELP),
)

SNAPSHOT = Step(
    key="snapshot-audio",
    label="Snapshot",
    title="Snapshot waveforms to a plain table",
    description=(
        "Copy `id`, `text` and the synthesized `audio` column into a plain "
        "`audio_wav` table, replacing it and its transcripts. Whisper binds to "
        "this copy instead of the `audio` table, a layout from before a "
        "Function could read another Function's column. Run it again after "
        "re-running synthesize-audio."
    ),
    run=snapshot.run,
    requires="run synthesize-audio first",
    tables=(ingest.TABLE, ingest.WAV_TABLE),
    params=params_from_signature(snapshot.run, help=_HELP),
)

TRANSCRIBE = Step(
    key="transcribe-audio",
    label="Transcribe",
    title="Whisper transcription",
    description=(
        "Register the Whisper Function (openai/whisper-large-v3-turbo by default; "
        "use model ID `openai/whisper-tiny` on a CPU worker) and fill a `transcript` "
        "column from the snapshotted `audio` waveform, running snapshot-audio "
        "first if the target table is missing. Closes the text -> speech -> text "
        "round-trip."
    ),
    run=transcribe.run,
    gpu=True,
    requires="run synthesize-audio first",
    tables=(ingest.TABLE, ingest.WAV_TABLE),
    params=params_from_signature(transcribe.run, help=_HELP),
)

EXPORT = Step(
    key="export-audio",
    label="Export",
    title="Export waveforms to .wav",
    description=(
        "Write each row's `audio` waveform to a 16-bit PCM WAV file in "
        "the output directory (default ./audio_out), named `<id>.wav`. Runs on the client "
        "with the stdlib `wave` module."
    ),
    run=export.run,
    requires="run synthesize-audio first",
    tables=(ingest.WAV_TABLE, ingest.TABLE),
    params=params_from_signature(export.run, help=_HELP, bounds={"limit": (0, None)}),
)

EXAMPLE = Example(
    name="audio",
    title="Text to speech and back",
    description=(
        "Seed text prompts, turn them into speech with MMS-TTS, transcribe the "
        "speech back with Whisper and export the waveforms as .wav files. Both "
        "models download on first use.\n\nRun the steps in order. Step 4 runs "
        "step 3 itself when the snapshot table is missing."
    ),
    modality="audio",
    steps=(INGEST, SYNTHESIZE, SNAPSHOT, TRANSCRIBE, EXPORT),
)
