from transformers import pipeline

# Load the generator model
generator = pipeline("text2text-generation", model="google/flan-t5-small")

def generate_answer(query, context, max_length=200):
    prompt = f"Context: {context}\n\nUser Question: {query}\nAnswer:"
    response = generator(prompt, max_length=max_length, do_sample=True)
    return response[0]["generated_text"]

