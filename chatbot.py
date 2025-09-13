from transformers import pipeline

# Load a text-generation pipeline
generator = pipeline("text-generation", model="gpt2")

# Generate text
output = generator("Hello, I am a customer support bot,", max_length=50)
print(output)
