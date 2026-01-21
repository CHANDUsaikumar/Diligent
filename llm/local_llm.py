from typing import Optional

class LocalLLM:
    """A tiny wrapper that tries to use transformers text-generation pipeline.

    Replace or extend with llama-cpp or another local runtime if desired.
    """
    def __init__(self, model_name: str = "gpt2"):
        self.model_name = model_name
        try:
            from transformers import pipeline
            self.pipe = pipeline("text-generation", model=model_name)
        except Exception as e:
            # Keep scaffold minimal; defer detailed install/usage notes to README
            raise RuntimeError(f"Failed to initialize local LLM pipeline for '{model_name}': {e}")

    def generate(self, prompt: str, max_tokens: int = 128) -> str:
        out = self.pipe(prompt, max_new_tokens=max_tokens, do_sample=False)
        # pipeline returns a list of dicts with 'generated_text'
        return out[0].get('generated_text', '')
