import urllib.request
import json

API_URL = "https://evnmomqpbd.execute-api.us-east-1.amazonaws.com/ocr"
IMAGE_PATH = "receipt.jpeg"

print(f"Testing Public OCR API at: {API_URL}")
print(f"Uploading {IMAGE_PATH}...")

with open(IMAGE_PATH, 'rb') as f:
    data = f.read()

req = urllib.request.Request(API_URL, data=data, method='POST')
req.add_header('Content-Type', 'image/jpeg')

try:
    with urllib.request.urlopen(req) as response:
        print(f"\nResponse Status: {response.getcode()}")
        print("Response Body:")
        print(json.loads(response.read().decode('utf-8')))
except urllib.error.HTTPError as e:
    print(f"\nHTTP Error {e.code}: {e.read().decode('utf-8')}")
