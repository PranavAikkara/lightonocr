"""
test_endpoint.py — Send a file to SageMaker Async endpoint and show where to find the result.

Usage:
    python test_endpoint.py <image_or_pdf_path>

The script uploads the file to S3, invokes the async endpoint, and prints
the S3 output location where the OCR result (JSON) will appear.
"""

import mimetypes
import os
import sys

import boto3

# Must match deploy.py config
REGION = "us-east-1"
ENDPOINT_NAME = "lightonocr-endpoint"
S3_BUCKET = "lightonocr-async-io"


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_endpoint.py <image_or_pdf_path>")
        sys.exit(1)

    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        sys.exit(1)

    # Read file
    with open(file_path, "rb") as f:
        file_data = f.read()

    # Detect content type
    content_type, _ = mimetypes.guess_type(file_path)
    if content_type is None:
        content_type = "application/octet-stream"

    file_name = os.path.basename(file_path)

    # Upload input to S3
    s3 = boto3.client("s3", region_name=REGION)
    input_key = f"input/{file_name}"
    print(f"Uploading {file_name} to s3://{S3_BUCKET}/{input_key} ...")
    s3.put_object(Bucket=S3_BUCKET, Key=input_key, Body=file_data)

    # Invoke async endpoint
    sm_runtime = boto3.client("sagemaker-runtime", region_name=REGION)
    print(f"Invoking endpoint: {ENDPOINT_NAME} ...")

    response = sm_runtime.invoke_endpoint_async(
        EndpointName=ENDPOINT_NAME,
        InputLocation=f"s3://{S3_BUCKET}/{input_key}",
        ContentType=content_type,
    )

    output_location = response["OutputLocation"]
    print(f"""
╔════════════════════════════════════════════════════════════╗
║  ✅ Invocation submitted!                                  ║
╠════════════════════════════════════════════════════════════╣
║  Input:   s3://{S3_BUCKET}/{input_key:<36}║
║  Output:  {output_location:<48}║
╠════════════════════════════════════════════════════════════╣
║  The OCR result will appear at the output location once    ║
║  processing is complete.                                   ║
║                                                            ║
║  Check with:                                               ║
║    aws s3 cp {output_location} result.json                 ║
║    cat result.json                                         ║
║                                                            ║
║  Output JSON format:                                       ║
║  {{"pages": [{{"page": 1, "text": "...extracted text..."}}]}}║
╠════════════════════════════════════════════════════════════╣
║  ⏳ If endpoint is cold (0 instances), allow 3-5 min       ║
║  for GPU provisioning before result appears.               ║
╚════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
