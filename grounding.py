from dds_cloudapi_sdk import Config
from dds_cloudapi_sdk import Client
from dds_cloudapi_sdk.image_resizer import image_to_base64
from dds_cloudapi_sdk.tasks.v2_task import V2Task

token_pools = [
    "e623f88671b2bd0a6702966b1acfd57c",
]

token = "e623f88671b2bd0a6702966b1acfd57c"
config = Config(token)
client = Client(config)

api_path = "/v2/task/dinox/detection"
api_body = {
    "model": "DINO-X-1.0",
    "prompt": {
        "type":"text",
        "text":"bottle.tv.chair.tape"
    },
    "targets": ["bbox"],
    "bbox_threshold": 0.25,
    "iou_threshold": 0.8
}

# 2.3. Create task with image URL
image_url = "detection_result.png"  # replace with your image URL
api_body["image"] = image_to_base64(image_url)
task = V2Task(api_path=api_path, api_body=api_body)

# 3. Run the task.
# task.set_request_timeout(10)  # set the request timeout in seconds，default is 5 seconds
client.run_task(task)

# 4. Get the result.
print(task.result)
