# Deployment Guide — LightOnOCR-2 on SageMaker

This guide covers deploying the OCR pipeline to AWS SageMaker Async Inference with GPU and scale-to-zero.

## Prerequisites

- **AWS CLI** configured (`aws configure` with your access key, secret, region)
- **Docker** installed and running
- **Python 3.10+** with `boto3` installed (`pip install boto3`)
- **AWS region**: `us-east-1` (cheapest GPU availability — change in `deploy.py` if needed)

## Option A: Automated Deployment (Recommended)

The `deploy.py` script handles everything:

```bash
# Deploy all resources
python deploy.py create

# When done, tear everything down
python deploy.py delete
```

This script will:
1. Create IAM role with SageMaker + S3 permissions
2. Create ECR repository
3. Build Docker image (~15-20 min first time, downloads model weights)
4. Push image to ECR
5. Create S3 bucket for async I/O
6. Create SageMaker model, endpoint config (async, scale-to-zero), and endpoint
7. Configure auto-scaling (min=0, max=1 instances)

> **⏳ The endpoint takes 5-10 minutes to become InService after creation.**

---

## Option B: Manual Deployment (Step-by-Step)

### 1. Set Variables

```bash
export AWS_REGION=us-east-1
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export ECR_REPO=lightonocr-inference
export IMAGE_URI=$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO:latest
```

### 2. Create ECR Repository

```bash
aws ecr create-repository --repository-name $ECR_REPO --region $AWS_REGION
```

### 3. Build & Push Docker Image

```bash
# Login to ECR
aws ecr get-login-password --region $AWS_REGION | \
  docker login --username AWS --password-stdin $ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com

# Build (downloads model, ~15-20 min first time)
docker build -t $ECR_REPO .

# Tag & push
docker tag $ECR_REPO:latest $IMAGE_URI
docker push $IMAGE_URI
```

### 4. Create IAM Role

```bash
# Create trust policy file
cat > trust-policy.json << 'EOF'
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Service": "sagemaker.amazonaws.com"},
    "Action": "sts:AssumeRole"
  }]
}
EOF

# Create role
aws iam create-role \
  --role-name lightonocr-sagemaker-role \
  --assume-role-policy-document file://trust-policy.json

# Attach policies
aws iam attach-role-policy --role-name lightonocr-sagemaker-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
aws iam attach-role-policy --role-name lightonocr-sagemaker-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess

export ROLE_ARN=arn:aws:iam::$ACCOUNT_ID:role/lightonocr-sagemaker-role
```

### 5. Create S3 Bucket

```bash
aws s3 mb s3://lightonocr-async-io --region $AWS_REGION
```

### 6. Create SageMaker Model

```bash
aws sagemaker create-model \
  --model-name lightonocr-model \
  --primary-container Image=$IMAGE_URI \
  --execution-role-arn $ROLE_ARN \
  --region $AWS_REGION
```

### 7. Create Async Endpoint Config

```bash
aws sagemaker create-endpoint-config \
  --endpoint-config-name lightonocr-endpoint-config \
  --production-variants '[{
    "VariantName": "AllTraffic",
    "ModelName": "lightonocr-model",
    "InstanceType": "ml.g4dn.xlarge",
    "InitialInstanceCount": 1,
    "ManagedInstanceScaling": {
      "Status": "ENABLED",
      "MinInstanceCount": 0,
      "MaxInstanceCount": 1
    }
  }]' \
  --async-inference-config '{
    "OutputConfig": {
      "S3OutputPath": "s3://lightonocr-async-io/output/"
    }
  }' \
  --region $AWS_REGION
```

### 8. Create Endpoint

```bash
aws sagemaker create-endpoint \
  --endpoint-name lightonocr-endpoint \
  --endpoint-config-name lightonocr-endpoint-config \
  --region $AWS_REGION

# Wait for it to become InService (5-10 min)
aws sagemaker wait endpoint-in-service --endpoint-name lightonocr-endpoint --region $AWS_REGION
```

---

## Testing the Endpoint

### Using the test script

```bash
python test_endpoint.py path/to/your/image.png
```

### Using AWS CLI directly

```bash
# Upload file to S3
aws s3 cp test-image.png s3://lightonocr-async-io/input/test-image.png

# Invoke async endpoint
aws sagemaker-runtime invoke-endpoint-async \
  --endpoint-name lightonocr-endpoint \
  --input-location s3://lightonocr-async-io/input/test-image.png \
  --content-type image/png \
  --region us-east-1

# Check output (wait for processing to complete)
aws s3 ls s3://lightonocr-async-io/output/
aws s3 cp s3://lightonocr-async-io/output/<output-file> result.json
cat result.json
```

### Testing locally (without AWS)

```bash
# Build and run the container
docker build -t lightonocr .
docker run -p 8080:8080 lightonocr

# Test with curl (needs GPU, otherwise very slow on CPU)
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: image/png" \
  --data-binary @test-image.png
```

---

## OCR Output Format

The result written to S3 is a JSON file:

```json
{
  "pages": [
    {"page": 1, "text": "Full extracted text from page 1..."},
    {"page": 2, "text": "Full extracted text from page 2..."}
  ]
}
```

- For **images**: a single page entry
- For **PDFs**: one entry per page

---

## Cost Summary

| Item | Cost |
|------|------|
| `ml.g4dn.xlarge` (when active) | ~$0.74/hr |
| Idle (0 instances) | $0.00/hr |
| S3 storage | ~$0.023/GB/month |
| ECR storage | ~$0.10/GB/month |
| **Typical low-usage** | **< $5/month** |

---

## Cleanup

```bash
# Automated
python deploy.py delete

# Manual
aws sagemaker delete-endpoint --endpoint-name lightonocr-endpoint
aws sagemaker delete-endpoint-config --endpoint-config-name lightonocr-endpoint-config
aws sagemaker delete-model --model-name lightonocr-model
aws ecr delete-repository --repository-name lightonocr-inference --force
aws s3 rb s3://lightonocr-async-io --force
aws iam detach-role-policy --role-name lightonocr-sagemaker-role --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
aws iam detach-role-policy --role-name lightonocr-sagemaker-role --policy-arn arn:aws:iam::aws:policy/AmazonS3FullAccess
aws iam delete-role --role-name lightonocr-sagemaker-role
```
