"""Simple Ollama HTTP client helper.

This module provides `generate_with_ollama` which posts a prompt to a locally
running Ollama HTTP API and returns a generated string. The Ollama HTTP API
can vary by version; this helper uses a best-effort approach to send a JSON
request and extract the text from common response shapes.

Example:
    from llm.ollama_client import generate_with_ollama

    text = generate_with_ollama("Tell me a joke.", model="llama2")
    print(text)

If your Ollama server uses a different endpoint or response format, you may
need to adjust the request payload or the response parsing heuristics below.
"""
from typing import Optional

import requests


def _parse_response(resp: requests.Response) -> str:
    """Try several heuristics to extract text from the Ollama response."""
    # If the server returned plain text, return it directly
    content_type = resp.headers.get("Content-Type", "")
    if "text/" in content_type:
        return resp.text

    # Attempt JSON parse
    try:
        data = resp.json()
    except ValueError:
        return resp.text

    # Common shapes
    if isinstance(data, dict):
        # direct text fields
        for key in ("text", "generated_text", "output", "response"):
            if key in data and isinstance(data[key], str):
                return data[key]

        # nested response
        if "response" in data and isinstance(data["response"], dict):
            r = data["response"]
            for k in ("content", "text", "output"):
                if k in r and isinstance(r[k], str):
                    return r[k]

        # OpenAI-like choices
        if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
            choice = data["choices"][0]
            if isinstance(choice, dict):
                # chat completion style
                if "message" in choice and isinstance(choice["message"], dict):
                    msg = choice["message"]
                    if "content" in msg and isinstance(msg["content"], str):
                        return msg["content"]
                # text field
                if "text" in choice and isinstance(choice["text"], str):
                    return choice["text"]

        # If output is a list, join string elements
        if "output" in data and isinstance(data["output"], list):
            parts = []
            for item in data["output"]:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    for k in ("content", "text"):
                        if k in item and isinstance(item[k], str):
                            parts.append(item[k])
            if parts:
                return "\n".join(parts)

    # Fallback to string representation
    return str(data)


def generate_with_ollama(
    prompt: str,
    model: str = "llama2",
    host: str = "http://localhost:11434",
    timeout: Optional[float] = 30.0,
) -> str:
    """Send `prompt` to a locally running Ollama HTTP API and return the generated text.

    Args:
        prompt: Prompt string to send to the model.
        model: Ollama model name to use.
        host: Base URL of the Ollama server (default http://localhost:11434).
        timeout: Request timeout in seconds.

    Returns:
        The generated text returned by the model.

    Raises:
        RuntimeError if the request fails or the server returns a non-200 status.
    """
    if not host:
        raise ValueError("host must be provided, e.g. 'http://localhost:11434'")

    url = host.rstrip("/") + "/api/generate"

    payload = {"model": model, "prompt": prompt}
    headers = {"Content-Type": "application/json"}

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to contact Ollama server at {url}: {e}")

    if resp.status_code != 200:
        # include body for debugging
        raise RuntimeError(f"Ollama returned status {resp.status_code}: {resp.text}")

    return _parse_response(resp)
