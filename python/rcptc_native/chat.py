"""Text-only Qwen4 chat rendering for a request-local tokenizers.Tokenizer."""

TEXT_SYSTEM = (
    "You are a text-only assistant. Answer the final request directly and concisely using "
    "the supplied context. No tools or workspace are available. Do not simulate tool calls "
    "or tool results."
)
TEMPLATES = ('qwen4', 'text-only', 'legacy')


def _encode(tok, text, as_data):
    # Special-looking text inside a user message is data. Toggle only on a
    # request-local tokenizer and restore the setting even if encoding fails.
    old = tok.encode_special_tokens
    try:
        tok.encode_special_tokens = as_data
        return tok.encode(text, add_special_tokens=False).ids
    finally:
        tok.encode_special_tokens = old


def encode_text(tok, text):
    return _encode(tok, text, True)


def wrap(tok, content, template='qwen4'):
    if template not in TEMPLATES:
        raise ValueError('unknown Qwen4 chat template')
    for token, expected in (('<|im_start|>', 248045), ('<|im_end|>', 248046),
                            ('<think>', 248068), ('</think>', 248069)):
        if tok.token_to_id(token) != expected:
            raise ValueError('unexpected Qwen4 control ID')

    def scaffold(text):
        return _encode(tok, text, False)

    prefix = []
    if template == 'text-only':
        prefix = (scaffold('<|im_start|>system\n') + encode_text(tok, TEXT_SYSTEM)
                  + scaffold('<|im_end|>\n'))
    close = '<think>\n\n</think>\n\n' if template == 'legacy' else '<think></think>'
    return (prefix + scaffold('<|im_start|>user\n') + content
            + scaffold('<|im_end|>\n<|im_start|>assistant\n' + close))


def render(tok, text, template='qwen4'):
    return wrap(tok, encode_text(tok, text), template)
