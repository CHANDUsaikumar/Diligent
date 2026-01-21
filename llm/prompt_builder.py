from typing import List, Optional


def build_prompt(
    contexts: List[str],
    question: str,
    max_context_chars: int = 15000,
    include_sources: bool = True,
) -> str:
    """Build a prompt that instructs an LLM to answer using ONLY the provided context.

    Args:
        contexts: list of text chunks (strings) retrieved from the vector DB.
        question: the user's question.
        max_context_chars: maximum total characters from contexts to include (simple clipping).
        include_sources: whether to include source markers in the context sections.

    Returns:
        A single prompt string suitable for sending to a local or remote LLM.

    Behavior / guidance encoded in the prompt:
    - The model MUST answer only using information found in the provided context sections.
    - If the answer cannot be found in the context, respond with: "I don't know." (do not hallucinate).
    - Provide a concise answer and, when possible, cite the context source by index (e.g. [1]).
    """
    # Clip contexts to avoid overly large prompts. We'll include contexts in order
    # until we reach the character budget; if a context must be truncated we
    # truncate it at the character boundary.
    selected = []
    total = 0
    for i, c in enumerate(contexts, start=1):
        if total >= max_context_chars:
            break
        remaining = max_context_chars - total
        if len(c) > remaining:
            # truncate and append ellipsis to indicate truncation
            truncated = c[: max(0, remaining - 3)] + "..."
            selected.append((i, truncated))
            total += len(truncated)
            break
        else:
            selected.append((i, c))
            total += len(c)

    # Build the context section with numbered entries
    if selected:
        context_sections = []
        for idx, text in selected:
            if include_sources:
                header = f"[Source {idx}]"
            else:
                header = ""
            # separate sections clearly
            context_sections.append(f"{header}\n{text}")
        context_block = "\n\n---\n\n".join(context_sections)
    else:
        context_block = "(No context available)"

    system_instruction = (
        "You are a helpful assistant. Answer the user's question using ONLY the information "
        "present in the provided Context sections below. Do NOT use any outside knowledge, "
        "and do NOT hallucinate. If the answer cannot be found in the context, respond with: "
        "\"I don't know.\" Do not invent facts. Be concise. When applicable, cite the source(s) in brackets like [1]."
    )

    prompt = (
        system_instruction
        + "\n\nContext:\n\n"
        + context_block
        + "\n\nQuestion:\n"
        + question
        + "\n\nAnswer:"
    )

    return prompt
