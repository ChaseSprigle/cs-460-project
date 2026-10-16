from transformers import pipeline

def main() -> None:
    # Example code that fetches and uses a local model
    model_name_or_path = "Qwen/Qwen3-1.7B"

    generator = pipeline(
        "text-generation", 
        model_name_or_path, 
        dtype="auto", 
        device_map="auto",
    )

    messages = [
        {"role": "user", "content": "Give me a short introduction to large language models."},
    ]
    messages = generator(messages, max_new_tokens=32768)[0]["generated_text"]
    print(messages[-1]["content"])

    messages.append({"role": "user", "content": "In a single sentence."})
    messages = generator(messages, max_new_tokens=32768)[0]["generated_text"]
    print(messages[-1]["content"])
