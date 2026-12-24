#!/usr/bin/env python3
"""Deploy AssemblyAI sync speech-to-text to a SageMaker real-time endpoint.

Usage:
    python deploy.py --model-package-arn <arn> --role-arn <arn>
    python deploy.py --model-package-arn <arn> --role-arn <arn> --instance-type ml.g7e.2xlarge,ml.g6e.2xlarge
    python deploy.py --model-package-arn <arn> --role-arn <arn> --model-only   # for batch transform
    python deploy.py --delete

With several instance types, SageMaker tries them in order and uses the first
one that has capacity.
"""
import argparse
import time

import boto3
from botocore.exceptions import ClientError


def delete(sm, name):
    for call, key in (
        (sm.delete_endpoint, "EndpointName"),
        (sm.delete_endpoint_config, "EndpointConfigName"),
        (sm.delete_model, "ModelName"),
    ):
        try:
            call(**{key: name})
            print(f"Deleted {key} {name}")
        except ClientError as e:
            # SageMaker answers "Could not find ..." when there is nothing to delete.
            if "Could not find" not in str(e):
                raise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-package-arn", help="from the AWS Marketplace configuration page, for your Region")
    p.add_argument("--role-arn", help="SageMaker execution role")
    p.add_argument("--instance-type", default="ml.g7e.2xlarge", help="one type, or several separated by commas")
    p.add_argument("--name", default="assemblyai-sync")
    p.add_argument("--region", default=None)
    p.add_argument("--model-only", action="store_true", help="create the model without an endpoint")
    p.add_argument("--delete", action="store_true", help="delete the endpoint, its configuration and the model")
    args = p.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)
    if args.delete:
        delete(sm, args.name)
        return
    if not (args.model_package_arn and args.role_arn):
        p.error("--model-package-arn and --role-arn are required")

    sm.create_model(
        ModelName=args.name,
        PrimaryContainer={"ModelPackageName": args.model_package_arn},
        ExecutionRoleArn=args.role_arn,
        EnableNetworkIsolation=True,  # required for AWS Marketplace model packages
    )
    print(f"Created model {args.name}")
    if args.model_only:
        return

    types = [t.strip() for t in args.instance_type.split(",")]
    if len(types) == 1:
        instances = {"InstanceType": types[0]}
    else:
        instances = {"InstancePools": [{"InstanceType": t, "Priority": i} for i, t in enumerate(types, 1)]}

    sm.create_endpoint_config(
        EndpointConfigName=args.name,
        ProductionVariants=[{
            "VariantName": "primary",
            "ModelName": args.name,
            "InitialInstanceCount": 1,
            **instances,
            # Each request keeps a GPU busy for a while, so send new ones to the least busy instance.
            "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
            # The model compiles on the GPU at startup, which takes 5 to 10 minutes.
            "ModelDataDownloadTimeoutInSeconds": 1800,
            "ContainerStartupHealthCheckTimeoutInSeconds": 1800,
        }],
    )
    sm.create_endpoint(EndpointName=args.name, EndpointConfigName=args.name)
    print(f"Creating endpoint {args.name} on {args.instance_type} (usually 10 to 20 minutes)...")

    t0 = time.time()
    while True:
        d = sm.describe_endpoint(EndpointName=args.name)
        status = d["EndpointStatus"]
        if status == "InService":
            print(f"InService after {time.time() - t0:.0f}s")
            return
        if status in ("Failed", "OutOfService"):
            raise SystemExit(f"{status}: {d.get('FailureReason', '')}\nRun with --delete before trying again.")
        time.sleep(20)


if __name__ == "__main__":
    main()
