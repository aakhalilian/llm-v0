"""
Milestone 10: the chat template, and which tokens the model is trained on.

A base model only continues text. A chat model needs to know whose turn it
is, answer, and then STOP. We teach that with a fixed layout built from four
special tokens that were reserved in the tokenizer since milestone 8.5:

    <|endoftext|>                               start of a conversation (as in pretraining)
    <|system|>You are a helpful assistant.<|end|>     optional
    <|user|>What is photosynthesis?<|end|>
    <|assistant|>It is how plants turn sunlight into food.<|end|>
    <|user|>...<|end|>
    <|assistant|>...<|end|>

(Shown on separate lines here; in the token stream they follow each other
directly, with no newlines between turns.)

THE LOSS MASK: train only on the assistant's replies
    Every token gets a mask value: 1 if the model should learn to PRODUCE it,
    0 if it is only context. The 1s are each assistant reply's content and the
    <|end|> that closes it (that <|end|> is how the model learns to stop).
    Everything else is 0: the system prompt, the user's words, and the role
    tokens themselves. At chat time WE insert <|assistant|> to say "your turn",
    so the model never needs to predict it.

        loss = -(1/|A|) Σ_{t in A} log p(x_t | x_<t),   A = positions with mask 1

    In code, a target whose mask is 0 becomes -100, which F.cross_entropy
    skips (its ignore_index), so the average is over the reply tokens only.

    Why bother: with the loss on every token, part of the training would go
    into imitating users' questions, a skill we never use. (Whether that
    matters at this scale is an experiment: --sft-loss-on all vs assistant.)

SAFETY OF THE SPECIAL TOKENS
    Message text is encoded with allow_special=False, so a user typing the
    literal text "<|assistant|>" gets ordinary characters, not a control
    token. Role tokens are inserted by id only.
"""

SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"
ROLE_TOKENS = {"system": SYSTEM_TOKEN, "user": USER_TOKEN, "assistant": ASSISTANT_TOKEN}


def special_id(tokenizer, token):
    if token not in tokenizer.special_token_to_id:
        raise ValueError(f"tokenizer has no {token}: chat needs the milestone 8.5 tokenizer (data/tokenizer_mix)")
    return tokenizer.special_token_to_id[token]


def render_conversation(tokenizer, messages):
    """
    Turn a conversation into token ids plus a loss mask of the same length.

    messages: list of {"role": "system" | "user" | "assistant", "content": str}
    Returns (ids, mask): two lists of ints; mask[i] is 1 where ids[i] is part
    of an assistant reply (its content or its closing <|end|>), else 0.
    """
    end_id = special_id(tokenizer, END_TOKEN)
    ids = [tokenizer.eot_id]
    mask = [0]
    for message in messages:
        role = message["role"]
        if role not in ROLE_TOKENS:
            raise ValueError(f"unknown role {role!r}")
        content_ids = tokenizer.encode(message["content"].strip())   # allow_special=False
        is_reply = 1 if role == "assistant" else 0
        ids.append(special_id(tokenizer, ROLE_TOKENS[role]))
        mask.append(0)                                   # the role token: never predicted
        ids.extend(content_ids)
        mask.extend([is_reply] * len(content_ids))
        ids.append(end_id)
        mask.append(is_reply)                            # learn to STOP after a reply
    return ids, mask


def render_prompt(tokenizer, messages):
    """
    The token ids to generate from: the conversation so far (ending with a
    user message), then <|assistant|> to say "your turn". The model's reply
    is everything it generates until it produces <|end|>.
    """
    ids, _ = render_conversation(tokenizer, messages)
    return ids + [special_id(tokenizer, ASSISTANT_TOKEN)]
