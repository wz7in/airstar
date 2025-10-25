import openai
import base64
import cv2
import numpy as np
from typing import Optional
from prompt import Prompt
import json

# set your OpenAI API key as an environment variable for security
import os

import prompt
os.environ["OPENAI_API_KEY"] = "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"

# --- Helper function to encode a cv2 image (NumPy array) to a Base64 string ---
def encode_cv2_image_to_base64(image_array: np.ndarray) -> str:
    """
    Encodes an image loaded as a NumPy array by OpenCV into a Base64 string.

    Args:
        image_array (np.ndarray): The image data in NumPy array format.

    Returns:
        str: The Base64 encoded string of the image.
    """
    # Use cv2.imencode to encode the image into a memory buffer.
    # We use .jpg for high compatibility and good compression.
    # The function returns a tuple: (success_flag, buffer)
    success, buffer = cv2.imencode('.jpg', image_array)
    
    # Check if encoding was successful
    if not success:
        raise ValueError("Could not encode image to JPEG format.")
        
    # Encode the buffer to a Base64 string
    base64_image = base64.b64encode(buffer).decode('utf-8')
    
    return base64_image

# --- Main function to make requests to the GPT-5-mini API ---
def ask_gpt5mini(
    prompt: str,
    image_array: Optional[np.ndarray] = None,
    max_tokens: int = 1024
) -> str:
    """
    Sends a request to the OpenAI GPT-4o model, supporting either
    text-only or text-and-image prompts.

    Args:
        prompt (str): The text prompt or question for the model.
        image_array (Optional[np.ndarray]): An image represented as a NumPy array (from cv2.imread).
        max_tokens (int): The maximum number of tokens to generate in the response.

    Returns:
        str: The model's text response or an error message.
    """
    try:
        # Initialize the OpenAI client.
        # It automatically reads the API key from the OPENAI_API_KEY environment variable.
        client = openai.OpenAI()

        # Build the message content. The content is a list of parts.
        content = [{"type": "text", "text": prompt}]

        # If an image array is provided, encode it and add it to the content list.
        if image_array is not None:
            print("Processing the provided image array...")
            try:
                # Get the Base64 encoded string of the image
                base64_image = encode_cv2_image_to_base64(image_array)
                
                # Construct the image part of the payload
                image_content = {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                }
                content.append(image_content)
            except ValueError as e:
                return f"Error encoding image: {e}"

        # Construct the final message payload for the API
        messages = [{
            "role": "user",
            "content": content
        }]

        # Send the request to the API
        print("Sending request to GPT-4o...")
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=messages,
            max_tokens=max_tokens
        )

        # Extract and return the response content
        return response.choices[0].message.content.strip()

    # Handle specific API errors for better feedback
    except openai.APIConnectionError as e:
        return f"Failed to connect to OpenAI API: {e}"
    except openai.AuthenticationError:
        return "OpenAI API key is invalid. Please check your credentials."
    except openai.RateLimitError as e:
        return f"API request rate limit exceeded: {e}"
    # Handle any other exceptions
    except Exception as e:
        return f"An unexpected error occurred: {e}"

# draw box 
def draw_box(image, box, color=(0, 255, 0), thickness=2):
    h, w, _ = image.shape
    x, y, bw, bh = box
    x1 = int((x ) * w)
    y1 = int((y) * h)
    x2 = int((x + bw) * w)
    y2 = int((y + bh) * h)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    return image


def vqa(user_question, image_array, history=[]):
    prompt = Prompt['VQA']
    prompt = prompt.replace("[Q]", user_question)
    history = [str(i)+". "+history[i] for i in range(len(history))]
    history = "\n".join(history) if len(history) > 0 else "None"
    prompt = prompt.replace("[H]", history)
    response = ask_gpt5mini(prompt=prompt, image_array=image_array)
    print("VQA Response:", response)
    return response
    

def task_planning(user_command, state):
    prompt = Prompt['task_planning']
    prompt = prompt.replace("[U]", user_command)
    # execution_history = [str(i)+". "+execution_history[i] for i in range(len(execution_history))]
    # execution_history = "\n".join(execution_history) if len(execution_history) > 0 else "None"
    # prompt = prompt.replace("[H]", execution_history)
    prompt = prompt.replace("[S]", state)
    print(prompt)
    response = ask_gpt5mini(prompt=prompt)
    return response


def object_detection_api(object_name_with_attributes, image_array):
    prompt = Prompt['Grounding']
    prompt = prompt.replace("[D]", object_name_with_attributes)
    response = ask_gpt5mini(prompt=prompt, image_array=image_array)
    response = json.loads(response)
    return np.array(response['box']) if response['found'] else None

# --- Example usage ---
if __name__ == "__main__":
    # image = cv2.imread(image_path)
    user_command = "Fly to the blue box, read the text on it, and then fly to the object described in the text."
    print("Task planning response:")
    print(task_planning(user_command=user_command, execution_history=[]))
    # if image is not None:
    #     print("\nText-and-image response:")
    #     print(ask_gpt4o(prompt="Tell me the bounding box of bottle. Return the coordinates in json format norm to [0, 1] with keys [x, y, w, h].", image_array=image))
    # else:
    #     print(f"Could not read image from path: {image_path}")