import dotenv
from openai import OpenAI
import base64

dotenv.load_dotenv()

client = OpenAI(
    api_key=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_KEY"),
    base_url=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_URL")
)

messages = [{"role": "user", "content": "Who are you"}]

completion = client.chat.completions.create(
    model="qwen3.8-flash",  # You can replace this with another deep thinking models
    messages=messages,
    extra_body={"enable_thinking": False},
    stream=False
)