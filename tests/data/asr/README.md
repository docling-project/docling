# Remote ASR fixtures

`fonada_v3.json` is a real response captured from
`POST https://api.fonada.ai/v3/asr/transcribe` on 2026-12-01.
The request used Bearer authentication, an 8.905-second MP3, and
`language_id=en`. The job identifier is redacted. No credentials are included.
The transcript, chunk fields, timestamps, and other response fields are unchanged.

A second request with the same upload and `language_id=en` also supplied
`response_format=verbose_json`, `model=kapture-v3`, and `language=en`.
Both requests returned HTTP 200 and the Fonada `transcript_chunks` schema.
This establishes that these extra fields were accepted in this test. It does not
establish that Fonada uses them. Docling's Fonada configuration therefore sends
`language_id` through `params` and does not require any OpenAI-specific fields.

The fixture records chunk time ranges, not word-level alignment. Tests for malformed
responses and multiple/overlapping segments use synthetic data separately.
