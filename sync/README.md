# AssemblyAI Speech-to-Text (Sync) - Input/Output Specification and Samples

Reference material for the **AssemblyAI Speech-to-Text (Sync)** model package on AWS Marketplace: send one recorded
audio file, get the transcript back in the same response. It runs on SageMaker real-time endpoints and in batch
transform jobs. Version 3.6.0 runs Universal-3.6 Pro.

For live audio, see [`stt-3-7-realtime-agent/`](../stt-3-7-realtime-agent).

This folder contains:

- [`sync-usage.ipynb`](sync-usage.ipynb) - end-to-end sample notebook (subscribe, deploy, transcribe, batch, clean up)
- [`examples/`](examples) - runnable Python examples
- [`data/input/`](data/input) - sample audio
- [`data/output/`](data/output) - the exact output each sample produces, captured from the model package

---

## Quick start

Before you start:

- Subscribe to the product on AWS Marketplace and copy the model package ARN for your Region from the Configuration
  step.
- Have a SageMaker execution role (`AmazonSageMakerFullAccess`, plus read/write access to the S3 bucket you use for
  batch transform).
- Check your service quota for the instance type, for example `ml.g7e.2xlarge for endpoint usage` or
  `ml.g6e.xlarge for transform job usage`. New accounts often start at 0.
- Set your Region with `--region` on each example, or `AWS_DEFAULT_REGION` in the environment.

```bash
pip install -r requirements.txt          # Python 3.10+

python examples/deploy.py --model-package-arn <arn> --role-arn <sagemaker-execution-role-arn>
python examples/invoke_realtime.py assemblyai-sync data/input/real-time/sample-10s.wav --timestamps

aws s3 cp --recursive data/input/batch s3://<bucket>/sync/in/
python examples/invoke_batch.py --model assemblyai-sync --input s3://<bucket>/sync/in/ --output s3://<bucket>/sync/out/

python examples/deploy.py --delete
```

| Example | What it does |
|---------|--------------|
| [`deploy.py`](examples/deploy.py) | Creates the model, endpoint configuration and endpoint. `--model-only` skips the endpoint; `--delete` removes everything |
| [`invoke_realtime.py`](examples/invoke_realtime.py) | Transcribes a file with `InvokeEndpoint` |
| [`invoke_batch.py`](examples/invoke_batch.py) | Transcribes files in S3 with a batch transform job |

---

## Real-time or batch

| | Real-time endpoint | Batch transform |
|---|---|---|
| Use it for | Transcripts within seconds, steady traffic | Large sets of recordings |
| Software price | Per hour of audio | Per machine hour |
| Audio length per file | 60 minutes | 60 minutes |
| File size | 25 MB | 100 MB (33 MB at 3 files at a time) |
| Time per request | 60 seconds | 1,000 seconds with `invoke_batch.py` |

An hour of audio fits in a real-time request when it's compressed: about 15 MB as Opus at 32 kbit/s. An hour of
16 kHz WAV is 115 MB, which is over both limits, so compress it (FLAC, MP3 or Opus) first.

SageMaker Asynchronous Inference isn't supported for AWS Marketplace models. Use batch transform for large jobs.

---

## Deployment

| | |
|---|---|
| Real-time instance types | `ml.g7e.2xlarge` (recommended), `ml.g6e.2xlarge`, `ml.g7.2xlarge` |
| Batch transform instance type | `ml.g6e.xlarge` |
| `ContainerStartupHealthCheckTimeoutInSeconds` | `1800` |
| `ModelDataDownloadTimeoutInSeconds` | `1800` |
| `EnableNetworkIsolation` | `True` (required for Marketplace model packages) |
| `TransformAmiVersion` (batch) | `al2-ami-sagemaker-batch-gpu-535` |

The model compiles on the GPU when it starts, which takes 5 to 10 minutes on top of the time SageMaker needs to get
the machine. To let SageMaker pick from several types, give `deploy.py` a list:
`--instance-type ml.g7e.2xlarge,ml.g6e.2xlarge`.

One instance works on 16 requests at once. Others wait up to 10 seconds for a place and then get HTTP 503, so retry
with backoff or add instances.

Marketplace model packages can't be deployed to SageMaker Serverless Inference.

---

## Input

One audio file per request, in any of these forms.

**1. Raw audio.** The body is the file, and `ContentType` is its type. Options go in the `CustomAttributes` parameter
of `InvokeEndpoint` as a JSON object of up to 1,024 characters.

```python
client.invoke_endpoint(
    EndpointName="assemblyai-sync",
    ContentType="audio/wav",
    CustomAttributes='{"timestamps": true}',
    Body=audio,
)
```

**2. Multipart.** `multipart/form-data` with an `audio` part and an optional `config` part (`application/json`). Use it
when the options are longer than 1,024 characters. `invoke_realtime.py` switches to it by itself.

**3. JSON.** `application/json` with the audio in base64. This is how a batch transform file carries its own options.

```json
{"audio_b64": "<base64 audio>", "content_type": "audio/wav", "config": {"timestamps": true}}
```

### Audio formats

| Format | Content type |
|---|---|
| WAV (16-bit) | `audio/wav` |
| MP3 | `audio/mpeg` |
| FLAC | `audio/flac` |
| Ogg (Opus or Vorbis) | `audio/ogg` |
| M4A, MP4 | `audio/mp4` |
| AAC (ADTS) | `audio/aac` |
| WebM | `audio/webm` |
| Raw 16-bit PCM | `audio/pcm`, with `sample_rate` and `channels` in the options |

Mono or stereo; stereo is mixed down to mono. Sample rates: 8, 16, 22.05, 24, 32, 44.1 and 48 kHz.

### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `language_code` | string or list | English | Language of the audio, for example `"es"`, or `["en", "es"]` for audio that mixes languages |
| `timestamps` | boolean | `false` | Add `start` and `end` to each word |
| `keyterms_prompt` | list of strings | none | Names and terms to listen for. Up to 100 terms and 8,000 characters in total |
| `prompt` | string | none | A description of the audio, for example `"A clinical dictation."`. Up to 6,000 characters |
| `conversation_context` | list of strings | none | Earlier turns of the same conversation, oldest first |
| `sample_rate`, `channels` | integers | none | For raw PCM only |

Language codes: `en`, `en_au`, `en_uk`, `es`, `de`, `fr`, `it`, `pt`, `tr`, `nl`, `sv`, `no`, `da`, `fi`, `hi`, `vi`,
`ar`, `he`, `ja`, `ur`, `zh`, `ko`, `ca`, `gl`, `ru`, `ro`, `et`, `fa`, `yue`, `af`, `mr`, `zu`, `xh`, `nn`. `en_au` and
`en_uk` return Australian and British spelling.

Set `language_code` to the language spoken in the audio. With the wrong language, the model can return a translation
instead of a transcript.

Speaker labels aren't supported in version 3.6.0. A request with `speaker_labels: true` gets HTTP 400.

---

## Output

`application/json`. The first two words of [`sample-10s.json`](data/output/real-time/sample-10s.json):

```json
{
  "text": "This is a LibriVox recording. All LibriVox recordings are in the public domain.",
  "words": [
    {
      "text": "This",
      "start": 3160,
      "end": 3617,
      "confidence": 0.9977262576907872
    },
    {
      "text": "is",
      "start": 3627,
      "end": 3857,
      "confidence": 0.999979138810205
    }
  ],
  "confidence": 0.9997484913697163,
  "audio_duration_ms": 10000,
  "session_id": "98e82580-0b82-47a4-8b8a-f2688c3b62a5",
  "request_time_ms": 55.860906000020805
}
```

| Field | Description |
|-------|-------------|
| `text` | The transcript, punctuated and formatted |
| `words[].text`, `words[].confidence` | Each word and the model's confidence in it, 0 to 1 |
| `words[].start`, `words[].end` | Milliseconds from the start of the audio, when `timestamps` is `true`. Left out for a word the model can't time |
| `confidence` | Confidence across the transcript, 0 to 1 |
| `audio_duration_ms` | Length of the audio |
| `session_id` | ID of the request. Include it when you contact support |
| `request_time_ms` | Processing time on the endpoint |

### Errors

The body of an error is JSON with `status`, `title` and `detail`. `InvokeEndpoint` raises `ModelError`, which carries
the status and body as `OriginalStatusCode` and `OriginalMessage`. Failed requests aren't billed.

A request over 25 MB never reaches the model: SageMaker refuses it with its own 413 and an empty message.

| Status | Cause |
|---|---|
| 400 | An unknown or invalid option (the detail names it), or audio that's too short or can't be read |
| 413 | Audio over 60 minutes |
| 415 | Unsupported format, sample rate or channel count |
| 503 | The instance is full. Retry with backoff |

---

## Batch transform

Each S3 object is one request, and its transcript is written to the output prefix as `<filename>.out`.
[`invoke_batch.py`](examples/invoke_batch.py) sets everything below.

- **Files at a time.** `MaxConcurrentTransforms=3` with `MaxPayloadInMB=33` is a good default. SageMaker caps the two
  multiplied together at 100 MB. A file over `MaxPayloadInMB` fails the job, so use `--files-at-a-time 1` for files of
  33 to 100 MB.
- **Options.** Batch transform can't send options with an audio file, so audio files run with the defaults: English,
  no word times. To set options, store each file in the JSON form above and pass `--content-type application/json`.
  [`sample-10s-timestamps.json`](data/input/batch-json/sample-10s-timestamps.json) is an example.
- **One format per job.** `ContentType` applies to every file in the job.
- **Job size.** A job is billed from the time its machine starts, and startup takes about 15 minutes whatever the size
  of the job. One large job costs less than many small ones.

---

## Usage metrics

Each billed request writes to CloudWatch in your account, namespace `AssemblyAI/Universal-3.6-Pro-Sync`. `ConsumedUnits`
is the hours of audio transcribed.

---

## Samples

| Input | Length | Real-time output (with timestamps) | Batch output (defaults) |
|-------|--------|------------------------------------|-------------------------|
| [`sample-10s.wav`](data/input/real-time/sample-10s.wav) | 10 s | [`sample-10s.json`](data/output/real-time/sample-10s.json) | [`sample-10s.wav.out`](data/output/batch/sample-10s.wav.out) |
| [`sample-30s.wav`](data/input/real-time/sample-30s.wav) | 30 s | [`sample-30s.json`](data/output/real-time/sample-30s.json) | [`sample-30s.wav.out`](data/output/batch/sample-30s.wav.out) |
| [`sample-60s.wav`](data/input/real-time/sample-60s.wav) | 60 s | [`sample-60s.json`](data/output/real-time/sample-60s.json) | [`sample-60s.wav.out`](data/output/batch/sample-60s.wav.out) |
| [`sample-10s-timestamps.json`](data/input/batch-json/sample-10s-timestamps.json) | 10 s | | [`sample-10s-timestamps.json.out`](data/output/batch-json/sample-10s-timestamps.json.out) |

The outputs come from version 3.6.0, on `ml.g7.2xlarge` (real-time) and `ml.g6e.xlarge` (batch).

The recordings are excerpts from the LibriVox recording of *Pride and Prejudice* by Jane Austen (solo version), converted
to 16 kHz mono 16-bit WAV. LibriVox recordings are in the public domain:
https://archive.org/details/solo_pride_librivox
