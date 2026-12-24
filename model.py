
from pathlib import Path

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


MODEL_PATH = str(
    Path.home() / "developments/2026/ia-practice/models/gemma-4-e2b"
)

model = None
processor = None
config = None


def load_model():
    global model, processor, config

    print(f"Loading Gemma 4 from {MODEL_PATH}...")

    model, processor = load(MODEL_PATH)
    config = load_config(MODEL_PATH)

    print("Gemma 4 ready!")


def generate_answer(messages):

    if model is None or processor is None:
        raise RuntimeError("Model has not been loaded.")

    # Convert conversation messages into a prompt.
    conversation = []

    for message in messages:
        role = message.get("role", "user").capitalize()
        content = message.get("content", "")

        conversation.append(f"{role}: {content}")

    prompt = "\n\n".join(conversation)

    # Apply Gemma's chat template.
    formatted_prompt = apply_chat_template(
        processor,
        config,
        prompt,
        num_images=0
    )

    # Generate response.
    response = generate(
        model,
        processor,
        formatted_prompt,
        image=None,
        max_tokens=400,
        temperature=0.0,
        verbose=False
    )

    return str(response).strip()
