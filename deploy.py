"""
deploy.py — Automate SageMaker Async Inference deployment (with scale-to-zero)

Usage:
    python deploy.py create   # Create all resources
    python deploy.py delete   # Tear down everything

Prerequisites:
    - AWS CLI configured (aws configure)
    - Docker installed and running
    - ECR login done (handled by this script)
"""

import argparse
import json
import subprocess
import sys
import time

import boto3

# ---------------------------------------------------------------------------
# Configuration — edit these as needed
# ---------------------------------------------------------------------------
REGION = "us-east-1"
PROJECT_NAME = "lightonocr"
ECR_REPO_NAME = f"{PROJECT_NAME}-inference"
SAGEMAKER_MODEL_NAME = f"{PROJECT_NAME}-model"
ENDPOINT_CONFIG_NAME = f"{PROJECT_NAME}-endpoint-config"
ENDPOINT_NAME = f"{PROJECT_NAME}-endpoint"
S3_BUCKET_NAME = f"{PROJECT_NAME}-async-io"
INSTANCE_TYPE = "ml.g4dn.xlarge"
ROLE_NAME = f"{PROJECT_NAME}-sagemaker-role"

# Auto-scaling: scale to zero after this many seconds of no requests
SCALE_IN_COOLDOWN = 300  # 5 minutes


def get_account_id():
    return boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]


# ---------------------------------------------------------------------------
# IAM Role
# ---------------------------------------------------------------------------
def create_sagemaker_role(iam):
    """Create IAM role for SageMaker with required permissions."""
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "sagemaker.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    try:
        resp = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="SageMaker execution role for LightOnOCR",
        )
        role_arn = resp["Role"]["Arn"]
        # Attach managed policies
        for policy in [
            "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",
            "arn:aws:iam::aws:policy/AmazonS3FullAccess",
        ]:
            iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn=policy)
        print(f"  Created IAM role: {role_arn}")
        # Wait for role propagation
        time.sleep(10)
        return role_arn
    except iam.exceptions.EntityAlreadyExistsException:
        role_arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
        print(f"  IAM role already exists: {role_arn}")
        return role_arn


# ---------------------------------------------------------------------------
# ECR
# ---------------------------------------------------------------------------
def create_ecr_repo(ecr):
    """Create ECR repository if it doesn't exist."""
    try:
        ecr.create_repository(repositoryName=ECR_REPO_NAME)
        print(f"  Created ECR repo: {ECR_REPO_NAME}")
    except ecr.exceptions.RepositoryAlreadyExistsException:
        print(f"  ECR repo already exists: {ECR_REPO_NAME}")


def get_ecr_uri():
    account_id = get_account_id()
    return f"{account_id}.dkr.ecr.{REGION}.amazonaws.com/{ECR_REPO_NAME}:latest"


def build_and_push_image():
    """Build Docker image and push to ECR."""
    account_id = get_account_id()
    ecr_base = f"{account_id}.dkr.ecr.{REGION}.amazonaws.com"

    print("  Logging into ECR...")
    login_cmd = f"aws ecr get-login-password --region {REGION} | docker login --username AWS --password-stdin {ecr_base}"
    subprocess.run(login_cmd, shell=True, check=True)

    print("  Building Docker image (this may take a while)...")
    subprocess.run(
        [
            "docker", "build",
            "--provenance=false",        # Prevents OCI manifest list (SageMaker requires standard Docker manifest)
            "--output", "type=docker",   # Forces standard Docker image format
            "-t", ECR_REPO_NAME, ".",
        ],
        check=True,
    )

    ecr_uri = get_ecr_uri()
    subprocess.run(["docker", "tag", f"{ECR_REPO_NAME}:latest", ecr_uri], check=True)

    print("  Pushing image to ECR...")
    subprocess.run(["docker", "push", ecr_uri], check=True)
    print(f"  Image pushed: {ecr_uri}")
    return ecr_uri


# ---------------------------------------------------------------------------
# S3
# ---------------------------------------------------------------------------
def create_s3_bucket(s3):
    """Create S3 bucket for async input/output."""
    try:
        if REGION == "us-east-1":
            s3.create_bucket(Bucket=S3_BUCKET_NAME)
        else:
            s3.create_bucket(
                Bucket=S3_BUCKET_NAME,
                CreateBucketConfiguration={"LocationConstraint": REGION},
            )
        print(f"  Created S3 bucket: {S3_BUCKET_NAME}")
    except s3.exceptions.BucketAlreadyOwnedByYou:
        print(f"  S3 bucket already exists: {S3_BUCKET_NAME}")
    except Exception as e:
        if "BucketAlreadyOwnedByYou" in str(e) or "BucketAlreadyExists" in str(e):
            print(f"  S3 bucket already exists: {S3_BUCKET_NAME}")
        else:
            raise


# ---------------------------------------------------------------------------
# SageMaker
# ---------------------------------------------------------------------------
def create_sagemaker_resources(sm, role_arn, ecr_uri):
    """Create SageMaker model, endpoint config, and endpoint."""

    # 1. Create Model
    print("  Creating SageMaker model...")
    try:
        sm.create_model(
            ModelName=SAGEMAKER_MODEL_NAME,
            PrimaryContainer={
                "Image": ecr_uri,
            },
            ExecutionRoleArn=role_arn,
        )
        print(f"  Model created: {SAGEMAKER_MODEL_NAME}")
    except sm.exceptions.ClientError as e:
        if "Cannot create already existing model" in str(e):
            print(f"  Model already exists: {SAGEMAKER_MODEL_NAME}")
        else:
            raise

    # 2. Create Endpoint Config (Async + scale-to-zero)
    print("  Creating endpoint config...")
    try:
        sm.create_endpoint_config(
            EndpointConfigName=ENDPOINT_CONFIG_NAME,
            ProductionVariants=[
                {
                    "VariantName": "AllTraffic",
                    "ModelName": SAGEMAKER_MODEL_NAME,
                    "InstanceType": INSTANCE_TYPE,
                    "InitialInstanceCount": 1,
                    "ManagedInstanceScaling": {
                        "Status": "ENABLED",
                        "MinInstanceCount": 0,
                        "MaxInstanceCount": 1,
                    },
                }
            ],
            AsyncInferenceConfig={
                "OutputConfig": {
                    "S3OutputPath": f"s3://{S3_BUCKET_NAME}/output/",
                },
            },
        )
        print(f"  Endpoint config created: {ENDPOINT_CONFIG_NAME}")
    except sm.exceptions.ClientError as e:
        if "Cannot create already existing" in str(e):
            print(f"  Endpoint config already exists: {ENDPOINT_CONFIG_NAME}")
        else:
            raise

    # 3. Create Endpoint
    print("  Creating endpoint (this takes 5-10 minutes)...")
    try:
        sm.create_endpoint(
            EndpointName=ENDPOINT_NAME,
            EndpointConfigName=ENDPOINT_CONFIG_NAME,
        )
    except sm.exceptions.ClientError as e:
        if "Cannot create already existing" in str(e):
            print(f"  Endpoint already exists: {ENDPOINT_NAME}")
            return
        else:
            raise

    # Wait for endpoint to be in service
    print("  Waiting for endpoint to become InService...")
    waiter = sm.get_waiter("endpoint_in_service")
    waiter.wait(
        EndpointName=ENDPOINT_NAME,
        WaiterConfig={"Delay": 30, "MaxAttempts": 60},
    )
    print(f"  ✅ Endpoint is InService: {ENDPOINT_NAME}")


# ---------------------------------------------------------------------------
# Setup auto-scaling
# ---------------------------------------------------------------------------
def setup_autoscaling():
    """Configure auto-scaling to allow scale-to-zero."""
    aas = boto3.client("application-autoscaling", region_name=REGION)

    resource_id = f"endpoint/{ENDPOINT_NAME}/variant/AllTraffic"

    aas.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        MinCapacity=0,
        MaxCapacity=1,
    )

    aas.put_scaling_policy(
        PolicyName=f"{PROJECT_NAME}-scale-policy",
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": 1.0,
            "CustomizedMetricSpecification": {
                "MetricName": "ApproximateBacklogSizePerInstance",
                "Namespace": "AWS/SageMaker",
                "Dimensions": [
                    {"Name": "EndpointName", "Value": ENDPOINT_NAME}
                ],
                "Statistic": "Average",
            },
            "ScaleInCooldown": SCALE_IN_COOLDOWN,
            "ScaleOutCooldown": 0,
        },
    )

    # 2. Step Scaling policy to wake up from 0 to 1 based on backlog existing
    # ApproximateBacklogSizePerInstance doesn't work when instances = 0 (division by zero)
    step_resp = aas.put_scaling_policy(
        PolicyName=f"{PROJECT_NAME}-step-scaling-from-zero",
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        PolicyType="StepScaling",
        StepScalingPolicyConfiguration={
            "AdjustmentType": "ChangeInCapacity",
            "StepAdjustments": [
                {
                    "MetricIntervalLowerBound": 0,
                    "ScalingAdjustment": 1
                }
            ],
            "Cooldown": 300,
            "MetricAggregationType": "Average"
        }
    )
    
    # 3. CloudWatch alarm for awakening from 0
    cw = boto3.client("cloudwatch", region_name=REGION)
    cw.put_metric_alarm(
        AlarmName=f"{PROJECT_NAME}-HasBacklogWithoutCapacity-Alarm",
        MetricName="HasBacklogWithoutCapacity",
        Namespace="AWS/SageMaker",
        Statistic="Average",
        Period=60,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        Dimensions=[{"Name": "EndpointName", "Value": ENDPOINT_NAME}],
        AlarmActions=[step_resp["PolicyARN"]]
    )

    print("  ✅ Auto-scaling configured (min=0, max=1) with scale-from-zero support")


# ---------------------------------------------------------------------------
# Create everything
# ---------------------------------------------------------------------------
def create():
    print("\n🚀 Deploying LightOnOCR-2 to SageMaker\n")

    iam = boto3.client("iam", region_name=REGION)
    ecr = boto3.client("ecr", region_name=REGION)
    s3 = boto3.client("s3", region_name=REGION)
    sm = boto3.client("sagemaker", region_name=REGION)

    print("[1/6] Creating IAM role...")
    role_arn = create_sagemaker_role(iam)

    print("[2/6] Creating ECR repository...")
    create_ecr_repo(ecr)

    print("[3/6] Building & pushing Docker image...")
    ecr_uri = build_and_push_image()

    print("[4/6] Creating S3 bucket...")
    create_s3_bucket(s3)

    print("[5/6] Creating SageMaker resources...")
    create_sagemaker_resources(sm, role_arn, ecr_uri)

    print("[6/6] Setting up auto-scaling...")
    setup_autoscaling()

    print(f"""
╔════════════════════════════════════════════════════════════╗
║  ✅ Deployment complete!                                   ║
╠════════════════════════════════════════════════════════════╣
║  Endpoint:  {ENDPOINT_NAME:<45}║
║  S3 Bucket: {S3_BUCKET_NAME:<45}║
║  Instance:  {INSTANCE_TYPE:<45}║
║  Region:    {REGION:<45}║
╠════════════════════════════════════════════════════════════╣
║  Output format in S3 (JSON):                               ║
║  {{"pages": [{{"page": 1, "text": "...ocr text..."}}]}}       ║
╠════════════════════════════════════════════════════════════╣
║  Test with:  python test_endpoint.py <image_path>          ║
╚════════════════════════════════════════════════════════════╝
""")


# ---------------------------------------------------------------------------
# Delete everything
# ---------------------------------------------------------------------------
def delete():
    print("\n🗑️  Tearing down LightOnOCR-2 resources\n")

    sm = boto3.client("sagemaker", region_name=REGION)
    ecr = boto3.client("ecr", region_name=REGION)
    iam = boto3.client("iam", region_name=REGION)

    # Delete endpoint
    try:
        sm.delete_endpoint(EndpointName=ENDPOINT_NAME)
        print(f"  Deleted endpoint: {ENDPOINT_NAME}")
        print("  Waiting for endpoint deletion...")
        waiter = sm.get_waiter("endpoint_deleted")
        waiter.wait(EndpointName=ENDPOINT_NAME)
    except Exception as e:
        print(f"  Endpoint delete skipped: {e}")

    # Delete endpoint config
    try:
        sm.delete_endpoint_config(EndpointConfigName=ENDPOINT_CONFIG_NAME)
        print(f"  Deleted endpoint config: {ENDPOINT_CONFIG_NAME}")
    except Exception:
        pass

    # Delete model
    try:
        sm.delete_model(ModelName=SAGEMAKER_MODEL_NAME)
        print(f"  Deleted model: {SAGEMAKER_MODEL_NAME}")
    except Exception:
        pass

    # Delete ECR repo
    try:
        ecr.delete_repository(repositoryName=ECR_REPO_NAME, force=True)
        print(f"  Deleted ECR repo: {ECR_REPO_NAME}")
    except Exception:
        pass

    # Detach policies and delete role
    try:
        for policy in [
            "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",
            "arn:aws:iam::aws:policy/AmazonS3FullAccess",
        ]:
            iam.detach_role_policy(RoleName=ROLE_NAME, PolicyArn=policy)
        iam.delete_role(RoleName=ROLE_NAME)
        print(f"  Deleted IAM role: {ROLE_NAME}")
    except Exception:
        pass

    print("\n  ✅ All resources deleted.")
    print(f"  NOTE: S3 bucket '{S3_BUCKET_NAME}' was NOT deleted (may contain data).")
    print("  Delete it manually:  aws s3 rb s3://{S3_BUCKET_NAME} --force\n")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy/teardown LightOnOCR-2")
    parser.add_argument("action", choices=["create", "delete"])
    args = parser.parse_args()

    if args.action == "create":
        create()
    else:
        delete()
