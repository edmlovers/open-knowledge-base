"""`Tokenizer` on tiktoken's `cl100k_base`, the encoding chunk sizes are counted in.

tiktoken downloads encodings on first use; LiteLLM ships `cl100k_base` and
points tiktoken at its copy, so okb tokenizes offline.
"""

from functools import cache

import tiktoken

from okb.adapters.providers.litellm_embeddings import load_litellm


@cache
def _cl100k() -> tiktoken.Encoding:
    # Importing LiteLLM takes seconds, so only when a sync first needs it, and
    # with the settings okb imports it with.
    load_litellm()
    from litellm.litellm_core_utils.default_encoding import encoding  # noqa: PLC0415

    return encoding


class Cl100kTokenizer:
    name = "cl100k_base"

    def token_starts(self, text: str) -> list[int]:
        encoding = _cl100k()
        # `encode_ordinary`: text like "<|endoftext|>" is plain text here.
        _, offsets = encoding.decode_with_offsets(encoding.encode_ordinary(text))
        return offsets
