import os
import sys
from openai import OpenAI
import base64

# Read API key from a normal environment variable name. Do NOT put the
# actual API key as the environment variable name — the original code used
# the secret itself as the key name, which raised KeyError.
API_KEY = os.getenv("NVAPI_KEY")
if not API_KEY:
    print(
        "Error: NVAPI_KEY environment variable is not set.\n"
        "Set it in your shell before running this script, for example:\n"
        "  export NVAPI_KEY='your_api_key_here'"
    )
    sys.exit(1)

client = OpenAI(
    base_url=os.getenv("NVAPI_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    api_key=API_KEY,
)

def verify_image(image_path):
    # Encode image (use the image_path argument)
    try:
        with open(image_path, "rb") as img_file:
            b64 = base64.b64encode(img_file.read()).decode("utf-8")
    except FileNotFoundError:
        print(f"Error: image file not found: {image_path}")
        return

    img_data = f"data:image/png;base64,{b64}"

    # Ask the model directly
    messages = [
        {
            "role": "system",
            "content": "You are an expert digital-media verifier. "
                       "Check for manipulation or mismatch with real-world context."
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_data}},
                {"type": "text",
                 "text": "Describe what is shown, note any visual anomalies, "
                         "and give a credibility score 0–1."}
            ]
        }
    ]

    resp = client.chat.completions.create(
        model="nvidia/nemotron-nano-12b-v2-vl",
        messages=messages,
        max_tokens=300,
    )

    # Print the model response (if present)
    try:
        print(resp.choices[0].message.content)
    except Exception:
        print("No response content available from model.")


if __name__ == "__main__":
    # Use the default filename the user had previously passed.
    verify_image("faketrump.png")
