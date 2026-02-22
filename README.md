# LightOnOCR: Serverless AWS SageMaker Pipeline

This project implements a fully automated, scale-to-zero optical character recognition (OCR) pipeline using the **LightOnOCR-2-1B** model (based on Qwen2-VL), running on AWS SageMaker and exposed via a serverless public API.

## 🏗️ Architecture

1. **Amazon API Gateway:** Provides a clean, public REST API endpoint for easy integration.
2. **AWS Lambda:** A Python handler that validates incoming requests, securely saves images to Amazon S3, and asynchronously triggers the SageMaker model.
3. **Amazon S3:** Acts as the high-throughput asynchronous queue and output storage, generating pre-signed URLs for clients to download results safely.
4. **Amazon SageMaker (Asynchronous Inference):** Runs a custom Docker container hosting the LLM with `torch.bfloat16`. 
   - Uses `ml.g4dn.xlarge` (T4 GPU) instances.
   - Automatically scales to `0` instances after 15 minutes of inactivity to completely pause billing.
   - Wakes up dynamically using targeted CloudWatch Step-Scaling metrics when a queue backlog is detected.

## 🚀 Quick Start / Deployment

This repository contains fully automated Boto3 deployment scripts. If you have an AWS account with your Access Keys configured locally, you can deploy the entire infrastructure in two steps:

1. **Deploy the SageMaker Endpoint (Wait ~15 minutes)**
   ```bash
   python deploy.py
   ```
   *This builds the Docker image, pushes it to ECR, and provisions the SageMaker Asynchronous Endpoint with the required scale-to-zero auto-scaling policies.*

2. **Deploy the Public API Wrapper (Wait ~1 minute)**
   ```bash
   python deploy_api.py
   ```
   *This connects API Gateway to a newly provisioned AWS Lambda, securely bridging the gap to SageMaker.*

## 🧪 Testing the API

Once deployed, the `deploy_api.py` script will yield a public URL. You can easily test it via Postman or cURL.

**Request:**
```bash
curl -X POST \
  https://YOUR-API-GATEWAY-URL.execute-api.us-east-1.amazonaws.com/ocr \
  -H "Content-Type: image/jpeg" \
  --data-binary "@test-receipt.jpg"
```

**Response:**
You will instantly receive a `202 Accepted` response with a pre-signed S3 URL.
```json
{
    "status": "processing",
    "message": "The file has been accepted...",
    "job_id": "c1f7b9...",
    "result_url": "https://lightonocr-async-io.s3.amazonaws.com/public-api/outputs/..."
}
```
*Note: Due to the scale-to-zero architecture, cold starts (the first request after 15 minutes of inactivity) will take approximately 4 to 5 minutes to process as the underlying GPU instance boots up. Polling the `result_url` will yield an AccessDenied/NotFound until the file is complete.*

## 📚 Production Guide

If you intend to modify the model, deploy this to a new AWS environment, or encounter scaling issues, please read the included **[PRODUCTION_GUIDE.md](PRODUCTION_GUIDE.md)**. 

The guide details the exact failure modes (and their fixes) specific to this stack, including:
- AWS Account Auto-scaling Limit failures.
- PyTorch CUDA `float16` NaN exceptions with Qwen2-VL.
- How to manage the `HasBacklogWithoutCapacity` step-scaling trigger.
