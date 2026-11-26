# Model loading, steering-vector extraction, vector injection and generation.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device():
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model(name, device):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = 'left'  # batched generation needs left padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # float32 keeps large injected activations numerically stable on MPS.
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
    return model, tok


def chat(tok, system, user):
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def mean_activations(model, tok, texts, batch_size=10):
    """Mean residual-stream output of every block, pooled over the tokens of each text (first token excluded).

    Returns (mean activation [layers, hidden], mean token norm [layers]).
    """
    sums, norms, n = None, None, 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors='pt', padding=True).to(model.device)
        hidden = model(**enc, output_hidden_states=True).hidden_states[1:]
        mask = enc['attention_mask'].clone()
        # The first real token carries a ~50x larger residual norm than any other position in this
        # model and would dominate both the mean and the difference, so it is left out of pooling.
        mask[mask.cumsum(1) == 1] = 0
        mask = mask.unsqueeze(-1).float()
        pooled = torch.stack([(h * mask).sum(1) / mask.sum(1) for h in hidden], 1)  # [batch, layers, hidden]
        norm = torch.stack([(h.norm(dim=-1, keepdim=True) * mask).sum(1) / mask.sum(1) for h in hidden], 1)
        sums = pooled.sum(0) if sums is None else sums + pooled.sum(0)
        norms = norm.sum(0) if norms is None else norms + norm.sum(0)
        n += pooled.shape[0]
    return (sums / n).cpu(), (norms / n).squeeze(-1).cpu()


def build_vectors(model, tok, pairs, emotion, batch_size=10):
    """Mean-difference steering direction (emotion minus neutral) for every layer."""
    positive, _ = mean_activations(model, tok, [p[emotion] for p in pairs], batch_size)
    negative, resid_norm = mean_activations(model, tok, [p['neutral'] for p in pairs], batch_size)
    diff = positive - negative
    return {'direction': diff / diff.norm(dim=-1, keepdim=True), 'diff_norm': diff.norm(dim=-1),
            'resid_norm': resid_norm}


class Injection:
    """Adds beta * unit direction to the output of one block for all token positions."""

    def __init__(self, model, layer, direction, beta):
        self.block = model.model.layers[layer]
        self.vector = (beta * direction).to(model.device, model.dtype)
        self.handle = None

    def hook(self, module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + self.vector,) + tuple(output[1:])
        return output + self.vector

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self.hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


@torch.no_grad()
def generate(model, tok, prompts, system, max_new_tokens, batch_size=10, injection=None):
    """Greedy generation. injection is None or (layer, unit direction, beta)."""
    answers = []
    for i in range(0, len(prompts), batch_size):
        texts = [chat(tok, system, p) for p in prompts[i:i + batch_size]]
        enc = tok(texts, return_tensors='pt', padding=True).to(model.device)
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                      top_k=None, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        if injection is None:
            out = model.generate(**enc, **kwargs)
        else:
            with Injection(model, *injection):
                out = model.generate(**enc, **kwargs)
        new_tokens = out[:, enc['input_ids'].shape[1]:]
        answers += [t.strip() for t in tok.batch_decode(new_tokens, skip_special_tokens=True)]
    return answers


@torch.no_grad()
def response_perplexity(model, tok, system, prompt, response):
    """Perplexity of the response under the unsteered model, conditioned on the default chat prompt."""
    prefix = tok(chat(tok, system, prompt), return_tensors='pt')['input_ids']
    answer = tok(response, return_tensors='pt', add_special_tokens=False)['input_ids']
    if answer.shape[1] == 0:
        return float('nan')
    ids = torch.cat([prefix, answer], 1).to(model.device)
    logits = model(ids).logits[0, prefix.shape[1] - 1:-1].float()
    loss = torch.nn.functional.cross_entropy(logits, ids[0, prefix.shape[1]:])
    return float(torch.exp(loss))
