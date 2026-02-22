# LightOnOCR SageMaker Production Guide 🚀

This guide provides a comprehensive overview of the LightOnOCR asynchronous inference pipeline deployed on AWS SageMaker. It explains the purpose of each file, how to replicate the deployment perfectly in a new environment, and how third parties can test the endpoint using Postman.

---

## 📂 1. Project Files Explained

Your project is now perfectly lean. Here is what each essential file does:

| File | Purpose |
| :--- | :--- |
| **`serve.py`** | **The Inference Server:** This is the Flask application that runs *inside* the SageMaker Docker container on the GPU instance. It loads the `LightOnOCR-2-1B` model at startup, handles the `/ping` health checks, and processes incoming images/PDFs on the `/invocations` route. **Crucial detail:** It forces the use of `torch.bfloat16` to prevent `device-side assert` NaN errors on T4 GPUs. |
| **`Dockerfile`** | **The Environment Builder:** Packages `serve.py`, PyTorch, Transformers, and `pypdfium2` into an Ubuntu container. It sets up the `ENTRYPOINT` so SageMaker knows how to start the Flask/Gunicorn server. |
| **`deploy.py`** | **The Infrastructure Automation Script:** This python script automates the entire AWS deployment. It builds the Docker image, pushes it to ECR, provisions the SageMaker Model, configures the Asynchronous Endpoint, and establishes the all-important **Scale-to-Zero Auto-Scaling policies**. |
| **`requirements.txt`** | **Python Dependencies:** Lists the precise pip packages required by `serve.py` inside the Docker container. |
| **`test_endpoint.py`** | **The Client Testing Tool:** A local Python script used to test the active endpoint. It uploads a local file to S3, triggers the SageMaker async invocation, and long-polls the S3 output bucket until the final JSON results appear. |

*(All temporary debugging files and patch scripts have been permanently deleted to keep your workspace clean).*

---

## 🏗️ 2. How to Replicate in Production (Without Issues)

If you ever need to tear this down or deploy it in a brand new AWS account, simply run `python3 deploy.py`. However, to avoid the two major silent blockers we encountered today, you must verify the following account limits *before* deploying.

### ⚠️ Pitfall 1: The AWS Service Quota "Double Counting" Bug
When SageMaker auto-scaling attempts to scale an endpoint from `0` to `1` instances, AWS temporarily calculates the required quota as `InitialInstanceCapacity (1) + ScaleUpDelta (1) = 2`. 
If your AWS account's Service Quota for `ml.g4dn.xlarge` is exactly `1`, **the scale-up will fail permanently** with a `ResourceLimitExceeded` error, and the endpoint will be stuck at 0.
* **The Fix:** Always ensure your AWS Service Quota for **"ml.g4dn.xlarge for endpoint usage"** is set to at least **2** in the destination AWS Region, even if you configure your max instances to 1.

### ⚠️ Pitfall 2: Qwen2-VL Float16 NaN Errors
The `LightOnOCR-2-1B` model is built on Qwen2-VL, which natively uses `bfloat16` precision. If deployed on an older GPU architecture (like the T4 inside `ml.g4dn.xlarge`) using standard `float16`, the model's internal attention mechanisms will overflow, producing NaNs and triggering complete inference cluster crashes (`CUDA error: device-side assert triggered`).
* **The Fix:** This is permanently resolved in `serve.py` (`def _pick_dtype()`), which now forces `torch.bfloat16` across the board. Do not revert this to `float16`.

### ⚠️ Pitfall 3: The Scale-to-Zero Trap
Default SageMaker Target Tracking auto-scaling cannot scale up from zero instances because it uses the `ApproximateBacklogSizePerInstance` metric, which stops calculating when `0` instances exist.
* **The Fix:** `deploy.py` has been heavily customized to deploy a **dual-policy scaling architecture**:
  1. A Target Tracking policy for standard scaling.
  2. A targeted **Step Scaling Policy** listening to the `HasBacklogWithoutCapacity` metric (which emits a `1` when requests hit an empty queue), acting as the "wake-up call" to scale from 0 to 1.

---

## 🧪 3. How to Test with Postman

Testing an *Asynchronous* SageMaker endpoint in Postman is different from standard REST APIs because it requires a two-step process: you first upload the file to S3, and then you ping SageMaker with the S3 URL.

To let someone else (e.g., a frontend developer) test this via Postman, give them the following instructions. You will first need to provide them with an AWS IAM Access Key and Secret Key that has permissions to access S3 and `sagemaker:InvokeEndpointAsync`.

### Step 1: Upload the Image to AWS S3 via Postman
1. **Create a New Request:** Set the method to **PUT**.
2. **URL:** `https://lightonocr-async-io.s3.us-east-1.amazonaws.com/test-uploads/sample.jpg` (Change `sample.jpg` to a unique name).
3. **Auth Tab:**
   * Type: **AWS Signature**
   * AccessKey & SecretKey: *(Provide your testing AWS keys)*
   * AWS Region: `us-east-1`
   * Service Name: `s3`
4. **Body Tab:**
   * Select **binary**.
   * Click "Select File" and choose a local image/receipt.
5. **Send the Request.** (You should get a `200 OK` empty response).

### Step 2: Trigger the SageMaker OCR Engine via Postman
1. **Create a New Request:** Set the method to **POST**.
2. **URL:** `https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/lightonocr-endpoint/async-invocations`
3. **Auth Tab:**
   * Type: **AWS Signature**
   * AccessKey & SecretKey: *(Provide your testing AWS keys)*
   * AWS Region: `us-east-1`
   * Service Name: `sagemaker`
4. **Headers Tab:**
   * Add a new header with Key: `X-Amzn-SageMaker-InputLocation`
   * Value: `s3://lightonocr-async-io/test-uploads/sample.jpg` *(This must exactly match where you uploaded it in Step 1)*.
5. **Send the request.**
   * You will receive an immediate `202 Accepted` response containing an `OutputLocation` header.
   * Example: `s3://lightonocr-async-io/output/sample.jpg.out`

### Step 3: Retrieve the Result
Because it scales from zero, the user must wait approximately **4 to 6 minutes** for the GPU instance to boot up. Once booted, the result JSON will be deposited in the output S3 location given in Step 2. They can access this JSON file directly via the AWS S3 Console, or by doing a final GET request in Postman to that output S3 URL (using AWS Signature auth again for S3).

---

## 🌎 4. Public API Wrapper

**Good news!** We have deployed a Serverless API Wrapper using **Amazon API Gateway** and **AWS Lambda**.

This allows anyone (like your frontend developers) to test the SageMaker OCR Engine *without needing AWS IAM Access Keys*.

### The Public Endpoint
`https://evnmomqpbd.execute-api.us-east-1.amazonaws.com/ocr`

### How to Test with Postman (The Easy Way)

1. **Create a POST Request** to the URL above.
2. Go to the **Body** tab.
3. Select **binary**.
4. Click **Select File** and pick an image or PDF.
5. In the **Headers** tab, make sure Postman added:
   * Key: `Content-Type`
   * Value: `image/jpeg` (or `image/png`, `application/pdf`)
6. **Send!**

You will receive an instant JSON response like this:
```json
{
    "status": "processing",
    "message": "The file has been accepted and is processing. Since GPUs scale from zero, it may take 4-5 minutes for the first request.",
    "job_id": "8bbbb9...",
    "result_url": "https://lightonocr-async-io.s3.amazonaws.com/public-api/outputs/..."
}
```

### Retrieving the Result
Simply copy the `result_url` from the JSON response and open it in your browser! 
* It is a **secure, pre-signed S3 URL** generated specifically for that file, lasting for 1 hour.
* If you open it immediately, you will get an `AccessDenied` or `NotFound` XML error, which is perfectly normal. Just refresh the browser every minute until the GPU boots up and saves the inference text file there!
