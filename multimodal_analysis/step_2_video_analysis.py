import dotenv
from openai import OpenAI
import base64

dotenv.load_dotenv()

client = OpenAI(
    api_key=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_KEY"),
    base_url=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_URL")
)

def get_messages(base64_video):
  

def encode_video(video_path):
  with open(video_path, "rb") as video_file:
    return base64.b64encode(video_file.read()).decode("utf-8")

base64_video = encode_video("tynkkynen.mp4")

completion = client.chat.completions.create(
  model="qwen4-max",
  messages=[
    {
      "role": "user",
      "content": [
        {
          "type": "video_url",
          "video_url": {"url": f"data:video/mp4;base64,{base64_video}"},
          "fps":2
        },
        {"type": "text", "text": "What scene does this video depict?"},
      ],
    }
  ],
)
print(completion.choices[0].message.content)