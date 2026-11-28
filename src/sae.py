"""Caricamento di Qwen3-1.7B-Base e dello SAE di Qwen-Scope, encoder/decoder dello SAE.

Convenzioni verificate in notebooks/01_setup (FVU 0.328 sul layer 14, minimo rispetto ai layer 13 e 15):
- lo SAE del file layer{N}.sae.pt legge l'uscita del layer N  ->  hidden_states[N + 1]
- encoder: topk(relu(h @ W_enc + b_enc), K)
- decoder: acts @ W_dec.T + b_dec   (W_dec e' [2048, 32768]: ogni colonna e' una feature)
"""

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen3-1.7B-Base"
SAE_REPO = "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100"
K = 100


def get_device():
    """GPU se disponibile, altrimenti CPU. bfloat16 in entrambi i casi (su CPU serve per la RAM)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return device, torch.bfloat16


def load_model():
    """Carica tokenizer e modello. Restituisce (model, tok)."""
    device, dtype = get_device()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map=device)
    model.eval()
    return model, tok


def load_sae(layer, device):
    """Scarica e prepara lo SAE di un layer. Restituisce un dizionario con i pesi e il layer."""
    path = hf_hub_download(SAE_REPO, f"layer{layer}.sae.pt")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "W_enc": sd["W_enc"].T.to(device),   # [2048, 32768]
        "b_enc": sd["b_enc"].to(device),     # [32768]
        "W_dec": sd["W_dec"].to(device),     # [2048, 32768]
        "b_dec": sd["b_dec"].to(device),     # [2048]
        "layer": layer,
    }


def sae_encode(sae, h):
    """Vettori del modello [n, 2048] -> feature [n, 32768] (al massimo K accese per riga)."""
    pre = h @ sae["W_enc"] + sae["b_enc"]
    relu = torch.relu(pre)
    values, indices = torch.topk(relu, K, dim=-1)
    acts = torch.zeros_like(relu)
    acts.scatter_(-1, indices, values)
    return acts


def sae_decode(sae, acts):
    """Feature [n, 32768] -> vettori ricostruiti [n, 2048]."""
    return acts @ sae["W_dec"].T + sae["b_dec"]


@torch.no_grad()
def get_feature_acts(model, tok, sae, text, skip_first=True):
    """Attivazioni delle feature per ogni token di un testo.

    Restituisce (acts, tokens):
    - acts: tensore [n_token, 32768]
    - tokens: lista dei token come testo
    Con skip_first=True il primo token viene escluso (ha valori anomali, vedi paper Qwen-Scope).
    """
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model(**enc, output_hidden_states=True)
    h = out.hidden_states[sae["layer"] + 1][0].float()
    acts = sae_encode(sae, h)
    tokens = [tok.decode(i) for i in enc["input_ids"][0]]
    if skip_first:
        return acts[1:], tokens[1:]
    return acts, tokens

