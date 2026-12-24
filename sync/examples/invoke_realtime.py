#!/usr/bin/env python3
"""Transcribe an audio file with an AssemblyAI sync real-time endpoint.

Usage:
    python invoke_realtime.py assemblyai-sync audio.wav
    python invoke_realtime.py assemblyai-sync audio.mp3 --timestamps
    python invoke_realtime.py assemblyai-sync audio.wav --config '{"language_code": "es"}' --json

A request can be up to 25 MB and take up to 60 seconds (SageMaker limits), and
the audio can be up to 60 minutes long. Compress long recordings: an hour of
16 kHz WAV is 115 MB, an hour of Opus at 32 kbit/s is about 15 MB.
"""
import argparse
import json
import pathlib
import uuid

import boto3
from botocore.config import Config

CONTENT_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".webm": "audio/webm",
}


def multipart(audio: bytes, content_type: str, config: dict):
    """Build a multipart/form-data body with `config` and `audio` parts."""
    boundary = uuid.uuid4().hex
    body = b"".join([
        f'--{boundary}\r\nContent-Disposition: form-data; name="config"\r\n'
        f"Content-Type: application/json\r\n\r\n{json.dumps(config)}\r\n".encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="audio"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode(),
        audio,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    return body, f"multipart/form-data; boundary={boundary}"


def transcribe(client, endpoint: str, audio: bytes, content_type: str, config: dict | None = None) -> dict:
    request = {"EndpointName": endpoint, "Body": audio, "ContentType": content_type}
    if config:
        options = json.dumps(config)  # escapes non-ASCII, which CustomAttributes needs
        if len(options) <= 1024:
            request["CustomAttributes"] = options
        else:  # too long for CustomAttributes, for example a long list of key terms
            request["Body"], request["ContentType"] = multipart(audio, content_type, config)
    return json.loads(client.invoke_endpoint(**request)["Body"].read())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("endpoint", help="endpoint name")
    p.add_argument("audio", help="audio file")
    p.add_argument("--timestamps", action="store_true", help="add start and end times to each word")
    p.add_argument("--config", type=json.loads, default={}, help="options as a JSON object (see the README)")
    p.add_argument("--json", action="store_true", help="print the whole response")
    p.add_argument("--region", default=None)
    args = p.parse_args()

    path = pathlib.Path(args.audio)
    content_type = CONTENT_TYPES.get(path.suffix.lower())
    if not content_type:
        p.error(f"unknown audio extension {path.suffix!r}; expected one of {', '.join(CONTENT_TYPES)}")
    config = {**args.config, "timestamps": True} if args.timestamps else args.config

    client = boto3.client("sagemaker-runtime", region_name=args.region, config=Config(read_timeout=70))
    result = transcribe(client, args.endpoint, path.read_bytes(), content_type, config)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    print(result["text"])
    if args.timestamps:
        print()
        for w in result["words"]:
            # A word the model could not time has no start or end.
            print(f"{w.get('start', '-'):>8} {w.get('end', '-'):>8}  {w['text']}")
    print(f"\n{result['audio_duration_ms'] / 1000:.1f} s of audio in {result['request_time_ms'] / 1000:.2f} s")


if __name__ == "__main__":
    main()
