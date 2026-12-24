#!/usr/bin/env python3
"""Transcribe many audio files from S3 with a SageMaker batch transform job.

Each S3 object is sent to the model as one request, and its transcript is
written to the output prefix as <filename>.out

Create the model first with deploy.py (add --model-only if you don't need an
endpoint).

Usage:
    python invoke_batch.py --model assemblyai-sync --input s3://bucket/in/ --output s3://bucket/out/
    python invoke_batch.py ... --content-type application/json   # files that carry their own options
    python invoke_batch.py ... --files-at-a-time 1               # needed for files over 33 MB
"""
import argparse
import time

import boto3

SAGEMAKER_MAX_MB = 100  # SageMaker's cap on files at a time x payload size


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="SageMaker model name")
    p.add_argument("--input", required=True, help="s3:// prefix containing the files")
    p.add_argument("--output", required=True, help="s3:// prefix for transcripts")
    p.add_argument("--content-type", default="audio/wav", help="audio/wav, audio/mpeg, application/json, ...")
    p.add_argument("--files-at-a-time", type=int, default=3)
    p.add_argument("--instance-type", default="ml.g6e.xlarge")
    p.add_argument("--region", default=None)
    args = p.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)
    job_name = f"{args.model}-{int(time.time())}"
    sm.create_transform_job(
        TransformJobName=job_name,
        ModelName=args.model,
        BatchStrategy="SingleRecord",
        MaxConcurrentTransforms=args.files_at_a_time,
        # A file over this size fails the job.
        MaxPayloadInMB=SAGEMAKER_MAX_MB // args.files_at_a_time,
        ModelClientConfig={"InvocationsTimeoutInSeconds": 1000, "InvocationsMaxRetries": 1},
        TransformInput={
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": args.input}},
            "ContentType": args.content_type,
            "CompressionType": "None",
            "SplitType": "None",  # one file is one request
        },
        TransformOutput={
            "S3OutputPath": args.output,
            "Accept": "application/json",
            "AssembleWith": "None",
        },
        TransformResources={
            "InstanceType": args.instance_type,
            "InstanceCount": 1,
            "TransformAmiVersion": "al2-ami-sagemaker-batch-gpu-535",
        },
    )
    print(f"Started transform job {job_name} (startup takes about 15 minutes)")

    while True:
        d = sm.describe_transform_job(TransformJobName=job_name)
        status = d["TransformJobStatus"]
        if status in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(30)
    if status != "Completed":
        raise SystemExit(f"{status}: {d.get('FailureReason', '')}")
    print(f"Completed. Transcripts are in {args.output}")


if __name__ == "__main__":
    main()
