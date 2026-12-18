# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import re
import unicodedata
import warnings
from functools import lru_cache
from hashlib import sha256
from typing import Any, Dict, List, Tuple, Union

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.prompts import ChatPromptTemplate, PromptTemplate

logger = logging.getLogger(__name__)

BOUNDARY_ARG = 'boundary'

_FORMAT_FIELD = re.compile(r'\{([A-Za-z_][A-Za-z0-9_]*)\}')

def data_boundary(text:str) -> str:
    """The suffix for the tags around untrusted data: the first 16 hex characters of the text's SHA-256.

    The same text always gets the same suffix, so cached responses still match,
    and a document cannot close its tag without containing its own hash.
    """
    return sha256(text.encode('utf-8')).hexdigest()[:16]

def _normalized(value:str) -> Tuple[str, List[int]]:
    """`value` case-folded and NFKC-normalised with format characters dropped, and the index in `value` of each character."""
    chars = []
    positions = []
    for (i, c) in enumerate(value):
        if unicodedata.category(c) == 'Cf':
            continue
        for n in unicodedata.normalize('NFKC', c).casefold():
            chars.append(n)
            positions.append(i)
    return (''.join(chars), positions)

def without_boundary(value:str, boundary:str) -> str:
    """`value` with every copy of `boundary` split by a hyphen, so it cannot close a tag carrying it.

    A copy matches regardless of case, NFKC-equivalent forms such as fullwidth digits,
    and format characters such as zero-width spaces.
    """
    while True:
        (normalized, positions) = _normalized(value)
        found = normalized.find(boundary)
        if found < 0:
            return value
        (start, split_at, end) = (positions[found], positions[found + 8], positions[found + len(boundary) - 1] + 1)
        if split_at == start:
            value = f'{value[:start]}{boundary[:8]}-{boundary[8:]}{value[end:]}'
        else:
            value = f'{value[:split_at]}-{value[split_at:]}'

def bounded_args(boundary_from:str, **values:Any) -> Dict[str, str]:
    """Prompt arguments for `values` as strings, plus the boundary derived from the value named `boundary_from`."""
    texts = {name: str(value) for (name, value) in values.items()}
    boundary = data_boundary(texts[boundary_from])
    args = {name: without_boundary(text, boundary) for (name, text) in texts.items()}
    args[BOUNDARY_ARG] = boundary
    return args

SINGLE_MESSAGE_WARNING = (
    'A custom prompt template names data arguments itself ({placeholders}), so it is sent as one message without hashed data tags. '
    'Write it as instructions only, without any data placeholders, to send the data inside hashed tags.'
)

@lru_cache(maxsize=None)
def _warn_single_message(instructions:str, placeholders:str) -> None:
    message = SINGLE_MESSAGE_WARNING.format(placeholders=placeholders)
    logger.warning(message)
    warnings.warn(message, UserWarning, stacklevel=3)

def data_prompt(instructions:str, data_template:str) -> Union[PromptTemplate, ChatPromptTemplate]:
    """`instructions` as the system message and `data_template` as the user message.

    A template that names one of the data arguments itself is a single-message
    template written before the split, and is rendered as one user message, as before.
    """
    data_args = set(_FORMAT_FIELD.findall(data_template)) - {BOUNDARY_ARG}
    named = sorted(arg for arg in data_args if f'{{{arg}}}' in instructions)
    if named:
        _warn_single_message(instructions, ', '.join(f'{{{arg}}}' for arg in named))
        return PromptTemplate(instructions)
    return ChatPromptTemplate(message_templates=[
        ChatMessage(role=MessageRole.SYSTEM, content=instructions),
        ChatMessage(role=MessageRole.USER, content=data_template),
    ])
