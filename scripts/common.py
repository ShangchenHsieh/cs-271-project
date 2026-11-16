"""Shared settings and helpers. All GPU scripts import from here so that
generation and hidden-state extraction use the same model and prompt."""
import json, re

MODEL = "Qwen/Qwen3-1.7B"           # fallback: "Qwen/Qwen3-0.6B"
BUDGETS = [256, 512, 768, 1024, 1536, 2048]   # thinking-token budgets B (cuts of one 2,048-token trace)
K = 4                                # samples per problem
ANSWER_MAX = 512                     # max tokens for the final answer after </think>
MAX_MODEL_LEN = 4096
INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
# Qwen3 recommended sampling for thinking mode
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)
HIDDEN_LAYERS = [7, 14, 21, 28]      # hidden_states index (0 = embeddings, 28 = last layer)
NS = [1, 2, 3, 4]                    # sample counts the allocator may choose (N <= K)
SEED = 271
# Budget forcing. A natural end closes the thinking block as the model would.
# A forced cut appends Qwen's recommended early-exit sentence before </think>.
THINK_CLOSE = "</think>\n\n"
EARLY_STOP = ("\n\nConsidering the limited time by the user, I have to give the solution "
              "based on the thinking directly now.\n</think>\n\n")
# Answer stage. "boxed" (default) prefills the answer box so the answer is a few tokens and the
# budget B really bounds the reasoning. "full" lets Qwen3 write its usual post-thinking solution,
# which re-derives the answer (~450 tokens) and so leaks compute past B (found in the pilot).
ANSWER_PREFIX = "**Final Answer**\n\\boxed{"
ANSWER_MAX_BOXED = 48


def answer_prompt_ids(tokenizer, prompt, think_ids, budget, think_end_id):
    """Token ids for the answer stage at budget B.
    think_ids: generated thinking tokens (may end with </think>).
    Returns (ids, used_thinking_tokens, forced)."""
    natural = think_end_id in think_ids
    if natural:
        think_ids = think_ids[:think_ids.index(think_end_id)]
    if natural and len(think_ids) <= budget:
        return prompt + think_ids + tokenizer.encode(THINK_CLOSE, add_special_tokens=False), len(think_ids), False
    cut = think_ids[:budget]
    return prompt + cut + tokenizer.encode(EARLY_STOP, add_special_tokens=False), len(cut), True


def answer_key(pred):
    """Cluster key for majority voting (normalized string)."""
    return _norm(pred) if pred is not None else None


def majority_acc(keys, correct):
    """Expected majority-vote correctness for one set of samples.
    keys: cluster key per sample (None = no answer, abstains); correct: bool per sample.
    Ties are broken uniformly at random, so the result is an expectation in [0, 1]."""
    votes, corr = {}, {}
    for k, c in zip(keys, correct):
        if k is None:
            continue
        votes[k] = votes.get(k, 0) + 1
        corr[k] = corr.get(k, False) or bool(c)
    if not votes:
        return 0.0
    top = max(votes.values())
    tied = [k for k, v in votes.items() if v == top]
    return sum(corr[k] for k in tied) / len(tied)


def expected_majority(keys, correct, n):
    """Mean majority-vote correctness over all size-n subsets of the K samples."""
    from itertools import combinations
    subsets = list(combinations(range(len(keys)), n))
    return sum(majority_acc([keys[i] for i in s], [correct[i] for i in s]) for s in subsets) / len(subsets)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prompt_ids(tokenizer, problem):
    """Token ids of the chat prompt (thinking mode on). Same function for vLLM and transformers."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": problem + INSTRUCTION}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return tokenizer.encode(text, add_special_tokens=False)


def last_boxed(text):
    if text is None:
        return None
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    rest = text[i + len("\\boxed"):]
    if not rest.startswith("{"):
        m = re.match(r"\s+([^\s$]+)", rest)
        return m.group(1).rstrip(".") if m else None
    depth = 0
    for k, ch in enumerate(rest):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return rest[1:k]
    return None


def _norm(a):
    if a is None:
        return None
    a = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{(.*?)\}", r"\1", a)
    for x in ["\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", " ", "$", "^\\circ", "^{\\circ}", "\\%", "%"]:
        a = a.replace(x, "")
    a = a.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").rstrip(".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", a):   # thousands separators: 987,436
        a = a.replace(",", "")
    a = re.sub(r"^0+(\d)", r"\1", a)
    if re.fullmatch(r"-?\d+(\.\d+)?", a):
        a = str(float(a)).rstrip("0").rstrip(".")
    return a


def is_correct(gold, answer_text):
    """True if the last \\boxed{} in answer_text equals gold.
    Uses math-verify (symbolic check); falls back to a normalized string match."""
    pred = last_boxed(answer_text)
    if pred is None:
        return False, None
    if _norm(pred) == _norm(gold):
        return True, pred
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$"))), pred
    except Exception:
        return False, pred
