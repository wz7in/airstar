# AirStar

AirStar combines a Tello drone, natural-language task planning, visual question answering, object detection, and gesture recognition. Run commands from the repository directory so that the HTML, images, and model files can be found.

## Configuration

Install the runtime dependencies in a Python environment:

```sh
python -m pip install -r requirements.txt
```

The dependency list includes Flask and pycocotools, which DDS CloudAPI imports, and constrains Sentry to the SDK-compatible 2.x series.

Provide credentials through the process environment. The variables in [.env.example](.env.example) document the configuration; `.env` files are not loaded automatically. For example, in PowerShell:

```powershell
$env:GPT_API_KEY = "your_gateway_api_key"
$env:DINO_API_TOKEN = "your_dino_x_api_token"
$env:GPT_BASE_URL = "https://kuaipao.ai/v1"
$env:GPT_MODEL = "gpt-6.1-sol"
python server.py
```

`GPT_BASE_URL` and `GPT_MODEL` default to the gateway and model configured in this version. They can be overridden for a compatible endpoint. Task planning and VQA send their prompts and camera images to that endpoint; DINO-X detection uses the DDS CloudAPI service.

Connect the computer to the Tello network and open `http://localhost:8000`. The server connects to the drone when the browser opens its WebSocket connection. Keep a valid Internet route available for the cloud services.

## Local improvements

- Keep the airborne drone alive during cloud planning, detection, and VQA requests.
- Stop interrupted task sequences, avoid joining the current thread, and preserve accurate failure and flight states.
- Convert Tello RGB frames to BGR consistently for detection and browser previews.
- Bound small-target searches and avoid overlapping task threads.
- Turn toward the detected target and issue one acknowledged `forward 100` command, skipping movement for a large or bottom-edge bounding box. This replaces the server's continuous tracker-guided approach and is not obstacle avoidance.
- Serve the logo explicitly instead of exposing the entire repository as static files.
- Keep API credentials in environment variables and exclude local caches and environment files from Git.

## Tests

With the runtime dependencies installed, run:

```sh
python -m unittest discover -v
```

The tests mock drone commands and cloud responses. They cover task execution, interruption, keepalive cleanup, frame colors, navigation commands, and API configuration. They do not validate physical flight, gesture-model inference, or live cloud-service access.
