import gc
import threading

import mlx.core as mx
from mlx_vlm import load, generate


MODEL_PATH = "/Users/hassennachar/developments/2026/ia-practice/models/qwen3.5-2b-4bit"

MAX_INPUT_TOKENS = 4096
MAX_NEW_TOKENS = 256

MAX_MEMORY = 3 * 1024**3
MAX_CACHE = 256 * 1024**2

model = None
processor = None

generation_lock = threading.Lock()


def load_model():
    global model, processor

    print("Configuring MLX memory limits...")

    mx.set_memory_limit(MAX_MEMORY)
    mx.set_cache_limit(MAX_CACHE)

    print(f"MLX memory limit: {MAX_MEMORY / 1024**3:.1f} GB")
    print(f"MLX cache limit: {MAX_CACHE / 1024**2:.0f} MB")

    print("Loading Qwen3.5 2B 4-bit...")

    model, processor = load(MODEL_PATH)

    gc.collect()
    mx.clear_cache()

    print("Qwen3.5 2B ready!")


def generate_answer(messages):

    if model is None or processor is None:
        raise RuntimeError("Model has not been loaded.")

    # Only one generation at a time
    with generation_lock:

        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        tokenizer = processor.tokenizer

        # Preserve the system instructions; never silently truncate the prompt.
        input_tokens = tokenizer.encode(
            prompt,
            add_special_tokens=False
        )

        if len(input_tokens) > MAX_INPUT_TOKENS:
            raise ValueError(
                f"Prompt has {len(input_tokens)} tokens; "
                f"limit is {MAX_INPUT_TOKENS}."
            )

        prompt = tokenizer.decode(
            input_tokens,
            skip_special_tokens=False
        )

        print(f"Input tokens: {len(input_tokens)}")

        mx.reset_peak_memory()

        try:
            result = generate(
                model,
                processor,
                prompt=prompt,
                max_tokens=MAX_NEW_TOKENS,
                verbose=False
            )

            response = result.text

            print(
                f"MLX peak memory: "
                f"{mx.get_peak_memory() / 1024**3:.2f} GB"
            )

            return response.strip()

        finally:
            gc.collect()
            mx.clear_cache()
