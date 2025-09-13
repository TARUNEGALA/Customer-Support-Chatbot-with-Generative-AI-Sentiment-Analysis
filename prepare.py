from datasets import load_dataset
import json

# Load the Customer Support FAQs Dataset
dataset = load_dataset("MakTek/Customer_support_faqs_dataset", split="train")

# Prepare the data in the desired format
faqs = [{"question": item["question"], "answer": item["answer"]} for item in dataset]

# Save the data to a JSON file
with open("data/faqs.json", "w") as f:
    json.dump(faqs, f, indent=2)
