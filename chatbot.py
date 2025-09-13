from transformers import pipeline
import gradio as gr

# Load a text-generation pipeline
generator = pipeline("text-generation", model="gpt2")

# Generate text
# output = generator("Hello, I am a customer support bot,", max_length=50)
output=gr.Textbox(lines=20, placeholder="Bot's response will appear here...")

print(output)
