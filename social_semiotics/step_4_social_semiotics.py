try:
    import base64

    import dotenv
    from openai import OpenAI
except ImportError as e:
    print(f"Error importing modules: {e}")
    raise

dotenv.load_dotenv()

client = OpenAI(
    api_key=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_KEY"),
    base_url=dotenv.get_key(dotenv.find_dotenv(), "LLM_API_URL")
)

def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode("utf-8")

try:
    completion = client.chat.completions.create(
        model="qwen4-max",
        messages=[
          {"role": "system", "content": "You are a helpful assistant."},
          {"role": "user", "content": "Summarize the benefits of solar energy in three bullet points."},
        ],
    )
    print(completion.choices[0].message.content)
    # To view the full response, uncomment the following line
    # print(completion.model_dump_json())
except Exception as e:
    print(f"Error message: {e}")