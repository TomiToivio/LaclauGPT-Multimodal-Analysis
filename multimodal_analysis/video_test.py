import dotenv
from openai import OpenAI
import base64

def encode_video(video_path):
  with open(video_path, "rb") as video_file:
    return base64.b64encode(video_file.read()).decode("utf-8")

base64_video = encode_video("tynkkynen.mp4")
dotenv.load_dotenv()

client = OpenAI(
    api_key=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_KEY"),
    base_url=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_URL")
)

completion = client.chat.completions.create(
  model="qwen4-max",
  messages=[
    {
      "role": "user",
      "content": [
        {
          "type": "video_url",
          "video_url": {
            "url": base64_video
          },
          "fps": 2
        },
        {
          "type": "text",
          "text": "Summarize what happens in this video"
        }
      ]
    }
  ]
)

print(completion.choices[0].message.content)