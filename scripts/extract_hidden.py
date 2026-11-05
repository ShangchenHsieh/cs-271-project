"""Save the hidden state of the last prompt token (before any generation).

Uses transformers in bf16 with the same weights and the same prompt_ids() as generate.py.
Output: <out>.npz with ids (n,), layers (L,), hidden (n, L, d) float16.

Run in WSL:  ~/ttc-venv/bin/python scripts/extract_hidden.py --split data/splits/pilot.jsonl --out runs/pilot/hidden.npz
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import MODEL, HIDDEN_LAYERS, read_jsonl, prompt_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = read_jsonl(a.split)[: a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    n_layers = model.config.num_hidden_layers
    assert max(HIDDEN_LAYERS) <= n_layers, (HIDDEN_LAYERS, n_layers)

    feats = np.zeros((len(rows), len(HIDDEN_LAYERS), model.config.hidden_size), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for i, r in enumerate(rows):  # batch size 1: no padding, exact last-token position
            ids = torch.tensor([prompt_ids(tok, r["problem"])], device="cuda")
            hs = model(ids, output_hidden_states=True).hidden_states
            feats[i] = torch.stack([hs[l][0, -1] for l in HIDDEN_LAYERS]).float().cpu().numpy()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, ids=np.array([r["id"] for r in rows]), layers=np.array(HIDDEN_LAYERS), hidden=feats)
    print(f"{len(rows)} problems, {len(HIDDEN_LAYERS)} layers x {feats.shape[-1]} dims in {time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
