import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "system",
            "content": "You are a senior data scientist. Explain concepts clearly with concrete examples. Keep responses under 200 words."
        },
        {
            "role": "user",
            "content": "What's the difference between bagging and boosting?"
        }
    ],
    temperature=0.3,
    max_tokens=300
)

print(response.choices[0].message.content)
print()
print(f"Tokens used - prompt: {response.usage.prompt_tokens}, "
      f"completion: {response.usage.completion_tokens}, "
      f"total: {response.usage.total_tokens}")