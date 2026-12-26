import gc
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_PATH = "/Users/hassennachar/developments/2026/ia-practice/models/llama-3.2-1b"

MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 250

device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = None
model = None


def load_model():
    global tokenizer, model

    print(f"Loading Llama 3.2 1B on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model_dtype = torch.float16 if device == "mps" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True
    ).to(device)

    model.eval()

    print("Llama 3.2 1B ready!")


def generate_answer(messages):

    if model is None or tokenizer is None:
        raise RuntimeError("Model has not been loaded.")

    prompt = ""

    for message in messages:
        role = message["role"]
        content = message["content"]

        prompt += f"{role.capitalize()}: {content}\n"

    prompt += "Assistant:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    del inputs, outputs
    gc.collect()

    if device == "mps":
        torch.mps.empty_cache()

    return response.strip()
