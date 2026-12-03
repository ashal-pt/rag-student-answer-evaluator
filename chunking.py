"""Split extracted study text into overlapping passages for later retrieval."""


def split_into_chunks(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into word-safe character windows with a little shared context.

    ``chunk_size`` and ``overlap`` are measured in characters. Adjacent chunks
    overlap so a sentence near a boundary is less likely to lose its context.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")

    remaining = " ".join(text.split())
    chunks = []
    while remaining:
        if len(remaining) <= chunk_size:
            chunks.append(remaining)
            break

        end = chunk_size
        # Prefer a nearby word boundary, without creating tiny chunks.
        boundary = remaining.rfind(" ", chunk_size // 2, chunk_size + 1)
        if boundary > 0:
            end = boundary
        chunks.append(remaining[:end].strip())

        next_start = max(end - overlap, 0)
        # Advance to a word boundary to avoid beginning in the middle of a word.
        next_space = remaining.find(" ", next_start)
        if next_space < 0 or next_space >= end:
            next_start = end
        else:
            next_start = next_space + 1
        remaining = remaining[next_start:]

    return chunks
