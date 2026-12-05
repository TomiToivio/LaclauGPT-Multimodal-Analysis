import base64

import dotenv
from openai import OpenAI

dotenv.load_dotenv()

client = OpenAI(
    api_key=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_KEY"),
    base_url=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_URL")
)

def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode("utf-8")

base64_image = encode_image("xxx/eagle.png")

completion = client.chat.completions.create(
  model="qwen4-max",
  messages=[
    {
      "role": "user",
      "content": [
        {
          "type": "image_url",
          "image_url": {"url": f"data:image/png;base64,{base64_image}"},
        },
        {"type": "text", "text": "Describe what you see in this image"},
      ],
    }
  ],
)
print(completion.choices[0].message.content)
