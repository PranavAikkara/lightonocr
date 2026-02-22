import zipfile
import boto3
import json
import time
import os

from deploy import REGION, S3_BUCKET_NAME, PROJECT_NAME, ENDPOINT_NAME

LAMBDA_FUNCTION_NAME = f"{PROJECT_NAME}-api-wrapper"
API_NAME = f"{PROJECT_NAME}-public-api"
ROLE_NAME = f"{PROJECT_NAME}-lambda-role"


def create_lambda_role():
    """Creates an IAM role specifically for the API Lambda to access S3 and SageMaker."""
    iam = boto3.client("iam", region_name=REGION)
    
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "lambda.amazonaws.com"},
                "Action": "sts:AssumeRole"
            }
        ]
    }
    
    try:
        role_response = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=json.dumps(trust_policy)
        )
        role_arn = role_response['Role']['Arn']
        print(f"Created Lambda role: {ROLE_NAME}")
    except iam.exceptions.EntityAlreadyExistsException:
        role_arn = iam.get_role(RoleName=ROLE_NAME)['Role']['Arn']
        print(f"Using existing Lambda role: {ROLE_NAME}")
        
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents"
                ],
                "Resource": "arn:aws:logs:*:*:*"
            },
            {
                "Effect": "Allow",
                "Action": [
                    "s3:PutObject",
                    "s3:GetObject"
                ],
                "Resource": f"arn:aws:s3:::{S3_BUCKET_NAME}/*"
            },
            {
                "Effect": "Allow",
                "Action": "sagemaker:InvokeEndpointAsync",
                "Resource": f"arn:aws:sagemaker:{REGION}:*:endpoint/{ENDPOINT_NAME}"
            }
        ]
    }
    
    iam.put_role_policy(
        RoleName=ROLE_NAME,
        PolicyName=f"{PROJECT_NAME}-lambda-policy",
        PolicyDocument=json.dumps(policy)
    )
    
    return role_arn


def create_lambda_function(role_arn):
    """Zips the python file and deploys it to AWS Lambda."""
    lam = boto3.client("lambda", region_name=REGION)
    
    # 1. Package the code into a ZIP file
    zip_filename = "api_lambda.zip"
    with zipfile.ZipFile(zip_filename, "w") as z:
        z.write("api_lambda.py")
        
    with open(zip_filename, "rb") as f:
        zipped_code = f.read()
        
    # 2. Deploy or Update
    try:
        response = lam.create_function(
            FunctionName=LAMBDA_FUNCTION_NAME,
            Runtime="python3.11",
            Role=role_arn,
            Handler="api_lambda.lambda_handler",
            Code={"ZipFile": zipped_code},
            Timeout=30,  # 30 seconds max execution
            Environment={
                "Variables": {
                    "S3_BUCKET_NAME": S3_BUCKET_NAME,
                    "ENDPOINT_NAME": ENDPOINT_NAME
                }
            }
        )
        print(f"Created Lambda function: {LAMBDA_FUNCTION_NAME}")
        func_arn = response['FunctionArn']
    except lam.exceptions.ResourceConflictException:
        print(f"Updating existing Lambda function: {LAMBDA_FUNCTION_NAME}")
        lam.update_function_code(
            FunctionName=LAMBDA_FUNCTION_NAME,
            ZipFile=zipped_code
        )
        
        # Wait for the Lambda update to finish before updating config
        while True:
            state = lam.get_function(FunctionName=LAMBDA_FUNCTION_NAME)['Configuration']['LastUpdateStatus']
            if state == 'Successful':
                break
            elif state == 'Failed':
                print("Error: Lambda code update failed.")
                break
            time.sleep(2)
            
        lam.update_function_configuration(
            FunctionName=LAMBDA_FUNCTION_NAME,
            Environment={
                "Variables": {
                    "S3_BUCKET_NAME": S3_BUCKET_NAME,
                    "ENDPOINT_NAME": ENDPOINT_NAME
                }
            }
        )
        func_arn = lam.get_function(FunctionName=LAMBDA_FUNCTION_NAME)['Configuration']['FunctionArn']
        
    # Clean up local zip
    if os.path.exists(zip_filename):
        os.remove(zip_filename)
        
    return func_arn


def create_api_gateway(lambda_arn):
    """Creates a public HTTP API Gateway and connects it to the Lambda function."""
    apigw = boto3.client("apigatewayv2", region_name=REGION)
    lam = boto3.client("lambda", region_name=REGION)

    # 1. Create the API Core
    try:
        apis = apigw.get_apis()['Items']
        api_id = next((api['ApiId'] for api in apis if api['Name'] == API_NAME), None)
        
        if not api_id:
            api_resp = apigw.create_api(
                Name=API_NAME,
                ProtocolType="HTTP",
                Description="Public REST API wrapper for OCR SageMaker endpoint"
            )
            api_id = api_resp['ApiId']
            print(f"Created API Gateway: {API_NAME} ({api_id})")
        else:
            print(f"Found existing API Gateway: {API_NAME} ({api_id})")
    except Exception as e:
        print(f"Failed to create API Gateway: {e}")
        return

    # 2. Add Lambda permission to allow API Gateway to invoke it
    stmt_id = f"apigw-{api_id}"
    try:
        lam.add_permission(
            FunctionName=LAMBDA_FUNCTION_NAME,
            StatementId=stmt_id,
            Action="lambda:InvokeFunction",
            Principal="apigateway.amazonaws.com",
            SourceArn=f"arn:aws:execute-api:{REGION}:{boto3.client('sts').get_caller_identity()['Account']}:{api_id}/*/*"
        )
    except lam.exceptions.ResourceConflictException:
        pass # Permission already exists

    # 3. Create the Integration (connecting API to Lambda)
    integrations = apigw.get_integrations(ApiId=api_id)['Items']
    integration_id = next((i['IntegrationId'] for i in integrations if i['IntegrationUri'] == lambda_arn), None)
    
    if not integration_id:
        int_resp = apigw.create_integration(
            ApiId=api_id,
            IntegrationType="AWS_PROXY",
            IntegrationUri=lambda_arn,
            PayloadFormatVersion="2.0"
        )
        integration_id = int_resp['IntegrationId']
        print("Created Lambda Integration.")

    # 4. Create the Route (POST /ocr)
    route_key = "POST /ocr"
    routes = apigw.get_routes(ApiId=api_id)['Items']
    route_id = next((r['RouteId'] for r in routes if r['RouteKey'] == route_key), None)
    
    if not route_id:
        apigw.create_route(
            ApiId=api_id,
            RouteKey=route_key,
            Target=f"integrations/{integration_id}"
        )
        print(f"Created Route: {route_key}")

    # Create an OPTIONS route for CORS
    options_key = "OPTIONS /{proxy+}"
    options_id = next((r['RouteId'] for r in routes if r['RouteKey'] == options_key), None)
    if not options_id:
        apigw.create_route(
            ApiId=api_id,
            RouteKey=options_key,
            Target=f"integrations/{integration_id}"
        )

    # 5. Deploy the API to a $default stage
    stages = apigw.get_stages(ApiId=api_id)['Items']
    stage_name = "$default"
    has_stage = any(s['StageName'] == stage_name for s in stages)
    
    if not has_stage:
        apigw.create_stage(
            ApiId=api_id,
            StageName=stage_name,
            AutoDeploy=True
        )
        print("Deployed API to $default stage.")

    api_url = f"https://{api_id}.execute-api.{REGION}.amazonaws.com/ocr"
    print("\n" + "="*80)
    print("🚀 PUBLIC API DEPLOYMENT COMPLETE 🚀")
    print("="*80)
    print(f"Your fully public endpoint is now live at:\n--->  {api_url}  <---")
    print("Test it in Postman by sending a POST request to this URL with an image in the binary body.")
    print("="*80)


if __name__ == "__main__":
    print("Deploying Serverless API Wrapper...")
    arn = create_lambda_role()
    
    # Wait 10 seconds for IAM role to propagate through AWS global systems
    print("Waiting for IAM role to propagate...")
    time.sleep(10)
    
    lam_arn = create_lambda_function(arn)
    create_api_gateway(lam_arn)
