import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/Users/hassennachar/developments/2026/ia-practice/models/finance-specialist-v7"

device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = None
model = None


def load_model():
    global tokenizer, model

    print(f"Loading model on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model_dtype = torch.float16 if device == "mps" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=model_dtype
    ).to(device)

    model.eval()

    print("Finance Specialist ready!")


def generate_answer(messages):

    if model is None or tokenizer is None:
        raise RuntimeError("Model has not been loaded.")

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return response.strip()