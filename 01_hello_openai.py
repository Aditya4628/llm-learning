import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv() #Reads .env file and makes the key available as a variable
client = OpenAI() # Creates API client


# this is the API call
response = client.chat.completions.create( # sends an HTTP request to OpenAI's server
    model="gpt-4o-mini", # which LLM to use
    messages=[ # list of dicts representing a convo, each dict has a role and content
        {
            "role": "system",  # instruction manual for the model
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",  # what you are actually asking
            "content": "Explain what an API is in two sentences."
        }
    ]
)

# API returns a response object, it's a list because API can return multiple responses in one call
# choices[0] grabs the first one
# .message.content extracts the actual text the model generated
print(response.choices[0].message.content)