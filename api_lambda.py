import base64
import json
import logging
import os
import uuid
import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
sm_runtime = boto3.client("sagemaker-runtime")

BUCKET_NAME = os.environ["S3_BUCKET_NAME"]
ENDPOINT_NAME = os.environ["ENDPOINT_NAME"]


def lambda_handler(event, context):
    try:
        # Allow CORS preflight
        if event.get("requestContext", {}).get("http", {}).get("method") == "OPTIONS":
            return _build_response(200, "CORS OK")

        # Basic validation
        body = event.get("body")
        if not body:
            return _build_response(400, "Error: Empty request body. Please send binary file data.")

        is_base64 = event.get("isBase64Encoded", False)
        if is_base64:
            file_bytes = base64.b64decode(body)
        else:
            file_bytes = body.encode("latin1")

        # Optional: guess extension based on content-type
        headers = event.get("headers", {})
        content_type = headers.get("content-type", "application/octet-stream")
        ext = "pdf" if "pdf" in content_type else "jpg"

        job_id = str(uuid.uuid4())
        input_key = f"public-api/inputs/{job_id}.{ext}"
        input_s3_uri = f"s3://{BUCKET_NAME}/{input_key}"

        # 1. Upload the file to S3
        logger.info(f"Saving {len(file_bytes)} bytes to {input_s3_uri}")
        s3.put_object(
            Bucket=BUCKET_NAME,
            Key=input_key,
            Body=file_bytes,
            ContentType=content_type,
        )

        # 2. Trigger SageMaker Async Inference
        logger.info(f"Invoking Endpoint {ENDPOINT_NAME} asynchronously...")
        response = sm_runtime.invoke_endpoint_async(
            EndpointName=ENDPOINT_NAME,
            ContentType=content_type,
            InputLocation=input_s3_uri,
        )
        
        # SageMaker decides the exact output full path, it returns it in OutputLocation
        output_location = response["OutputLocation"]
        # e.g. s3://bucket/output/123-456.out
        output_key = output_location.split(f"s3://{BUCKET_NAME}/")[1]

        # 3. Generate a Pre-signed URL so the user can download the result directly from S3
        # The URL works for 1 hour (3600 seconds)
        presigned_url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": BUCKET_NAME, "Key": output_key},
            ExpiresIn=3600,
        )

        return _build_response(202, {
            "status": "processing",
            "message": "The file has been accepted and is processing. Since GPUs scale from zero, it may take 4-5 minutes for the first request.",
            "job_id": job_id,
            "result_url": presigned_url,
            "note": "Save the result_url. Do a GET request to it continuously. It will return 404/Access Denied until the file is ready, then it will return the JSON."
        })

    except Exception as e:
        logger.exception("Lambda failed")
        return _build_response(500, f"Internal Error: {str(e)}")


def _build_response(status_code, body):
    if isinstance(body, str):
        body = {"message": body}
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        },
        "body": json.dumps(body),
    }
