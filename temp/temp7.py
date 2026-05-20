from openai import OpenAI

# Initialize client
client = OpenAI(
    api_key="sk-KUsgVu4H81cX1eGxyq_YLg"
)

# Simple test request
response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {"role": "user", "content": "Hello, OpenAI!"}
    ]
)

# Print response
print(response.choices[0].message.content)