"""Pipeline condivisa per Qwen3, Qwen-Scope e MCTest."""
from contextlib import contextmanager
from dataclasses import dataclass
import csv
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HF_HOME = Path(os.environ.get(
    "HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
)).expanduser()
HUB_CACHE = Path(os.environ.get(
    "HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", HF_HOME / "hub")
)).expanduser()
MODEL_ID = "Qwen/Qwen3-1.7B-Base"
SAE_REPO = "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100"
DATA_ID = "sagnikrayc/mctest"
LAYER, WIDTH, K = 14, 32768, 100
LABELS = ("A", "B", "C", "D")
REFERENCE = "The Eiffel Tower is one of the most famous monuments in Paris."
NEUTRAL = "I am thinking about"
ALPHAS = (0.25, 0.5)
SELECTION_CONFIG = {
    "version": 1,
    "n_features": 50,
    "seed": 0,
    "answer_method": "top_mean_last_token",
    "answer_max_density": 0.20,
    "prompt_method": "permute_all_ids_then_filter",
    "prompt_min_density": 0.005,
    "prompt_max_density": 0.05,
}
GIB = 1024**3


@dataclass(frozen=True)
class Config:
    cache: Path = Path(os.environ.get("SAE_CACHE_DIR", HUB_CACHE)).expanduser()
    results: Path = Path(os.environ.get("SAE_RESULTS_DIR", ROOT / "results")).expanduser()
    model_revision: str = "main"
    sae_revision: str = "main"
    data_revision: str = "refs/convert/parquet"
    allow_download: bool = True
    device: str = "auto"
    precision: str = "auto"


def check_environment(data=False):
    """Verifica il kernel attivo, incluse le librerie native."""
    packages = ["torch", "transformers", "accelerate", "huggingface_hub", "psutil"]
    if data:
        packages += ["datasets", "pyarrow"]
    versions, errors = {}, []
    for name in packages:
        try:
            import_module(name)
            versions[name] = metadata.version(name)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if not errors:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Model
        except Exception as exc:
            errors.append(f"Supporto Qwen3: {exc}")
    if errors:
        raise RuntimeError(f"Kernel: {sys.executable}\n" + "\n".join(errors))
    return versions


def runtime(cfg):
    import torch

    if cfg.device not in ("auto", "cuda", "cpu"):
        raise ValueError("device deve essere auto, cuda o cpu.")
    device = "cuda" if cfg.device == "auto" and torch.cuda.is_available() else cfg.device
    device = "cpu" if device == "auto" else device
    native_bf16 = False
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA non disponibile in questo kernel.")
        major, minor = torch.cuda.get_device_capability()
        try:
            torch.empty(1, device=device).add_(1)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            raise RuntimeError(
                f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU {major}.{minor}: "
                "impossibile eseguire un'operazione CUDA. Verifica build e driver."
            ) from exc
        native_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
    precision = cfg.precision
    if precision == "auto":
        precision = "bfloat16" if native_bf16 else ("float16" if device == "cuda" else "float32")
    allowed = {"float32", "float16", "bfloat16"} if device == "cuda" else {"float32"}
    if precision not in allowed or (precision == "bfloat16" and not native_bf16):
        raise ValueError(f"Precisione {precision} non supportata dal profilo {device}.")
    return device, getattr(torch, precision)


def check_resources(stage, device="cpu", *, ram=0, vram=0, disk=0, path=ROOT):
    import psutil
    import torch

    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    info = {"ram_available": psutil.virtual_memory().available,
            "disk_free": shutil.disk_usage(path).free}
    minimums = {"ram_available": ram, "disk_free": disk}
    if device == "cuda":
        info["vram_free"], info["vram_total"] = torch.cuda.mem_get_info()
        minimums["vram_free"] = vram
    for name, minimum in minimums.items():
        if info[name] < minimum:
            raise RuntimeError(
                f"{stage}: {name} {info[name] / GIB:.2f} GiB, "
                f"stima minima {minimum / GIB:.2f} GiB."
            )
    return {name: round(value / GIB, 2) for name, value in info.items()}


def _cached_first(cfg, fetch, estimate):
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return fetch(True)
    except LocalEntryNotFoundError:
        if not cfg.allow_download:
            raise RuntimeError(f"Cache incompleta in {cfg.cache}. Abilita il download o popola la cache.")
        check_resources("Download in cache", disk=estimate, path=cfg.cache)
        return fetch(False)


def load_model(cfg, profile):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype = profile
    weights = int(1.7e9 * torch.empty((), dtype=dtype).element_size())
    check_resources("Caricamento Qwen3", device, ram=weights + GIB,
                    vram=weights + GIB, path=cfg.cache)

    def fetch(local):
        folder = Path(snapshot_download(
            MODEL_ID, revision=cfg.model_revision, cache_dir=cfg.cache,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
            local_files_only=local,
        ))
        required = ("config.json", "tokenizer_config.json")
        index = folder / "model.safetensors.index.json"
        files = set(read_json(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if not all((folder / f).is_file() for f in (*required, *files)) or not (
            (folder / "tokenizer.json").is_file()
            or all((folder / f).is_file() for f in ("vocab.json", "merges.txt"))
        ):
            if local:
                from huggingface_hub.errors import LocalEntryNotFoundError
                raise LocalEntryNotFoundError("Snapshot Qwen3 incompleto.")
            raise RuntimeError("Snapshot Qwen3 incompleto dopo il download.")
        return folder

    folder = _cached_first(cfg, fetch, 4 * GIB)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, torch_dtype=dtype, device_map={"": device}, local_files_only=True
    ).eval()
    return model, tok, folder.name


def load_sae(cfg, device, layer=LAYER):
    import torch
    from huggingface_hub import hf_hub_download

    check_resources("Caricamento SAE", device, ram=768 * 1024**2, vram=768 * 1024**2)
    path = Path(_cached_first(cfg, lambda local: hf_hub_download(
        SAE_REPO, f"layer{layer}.sae.pt", revision=cfg.sae_revision,
        cache_dir=cfg.cache, local_files_only=local,
    ), GIB))
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if raw["W_enc"].shape != (WIDTH, 2048) or raw["W_dec"].shape != (2048, WIDTH):
        raise ValueError("Dimensioni SAE incompatibili.")
    sae = {key: raw[key].to(device=device, dtype=torch.float32)
           for key in ("W_enc", "b_enc", "W_dec", "b_dec")}
    sae["W_enc"] = sae["W_enc"].T
    return sae, path.parent.name


def load_mctest(cfg):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    splits = ("train", "validation", "test")

    def fetch(local):
        folder = Path(snapshot_download(
            DATA_ID, repo_type="dataset", revision=cfg.data_revision,
            cache_dir=cfg.cache, allow_patterns=["mc160/*/*.parquet"],
            local_files_only=local,
        ))
        paths = {split: sorted(folder.glob(f"mc160/{split}/*.parquet")) for split in splits}
        if not all(paths.values()):
            if local:
                from huggingface_hub.errors import LocalEntryNotFoundError
                raise LocalEntryNotFoundError("Snapshot MCTest incompleto.")
            raise RuntimeError("MCTest mc160 incompleto dopo il download.")
        return folder, paths

    check_resources("Preparazione MCTest", ram=256 * 1024**2, disk=128 * 1024**2, path=cfg.cache)
    folder, paths = _cached_first(cfg, fetch, GIB)
    data = load_dataset("parquet", data_files={k: list(map(str, v)) for k, v in paths.items()},
                        cache_dir=str(cfg.cache / "processed_mctest"))
    return data, folder.name


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def _atomic_output(path):
    """Pubblica un file completo anche se il kernel si interrompe durante la scrittura."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="") as f:
            temporary = Path(f.name)
            yield f
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    with _atomic_output(path) as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Run:
    """Isola le configurazioni e salva ogni unità completata in un file atomico."""

    def __init__(self, cfg, stage, manifest):
        manifest = {"schema": 1, **manifest}
        # Keep the paths short on Windows; the manifest is also checked in full.
        self.path = cfg.results / stage / fingerprint(manifest)[:24]
        path = self.path / "manifest.json"
        if path.exists():
            if read_json(path) != manifest:
                raise ValueError(f"Manifest incompatibile: {path}")
        else:
            write_json(path, manifest)

    def item(self, key, compute):
        path = self.path / "items" / f"{fingerprint(key)[:24]}.json"
        if not path.is_file():
            check_resources("Checkpoint", disk=16 * 1024**2, path=self.path)
            write_json(path, {"key": key, "value": compute()})
        record = read_json(path)
        if record["key"] != key:
            raise ValueError(f"Checkpoint incompatibile: {path}")
        return record["value"]

    def save(self, filename, data):
        path = self.path / filename

        if path.exists():
            if read_json(path) != data:
                raise FileExistsError(
                    f"Risultato esistente con contenuto diverso: {path}. "
                    "Il file non è stato modificato. "
                    "Usa un nuovo run o un nuovo nome per conservare "
                    "entrambe le versioni."
                )
            return path

        write_json(path, data)
        return path


    def save_summary_csv(self, rows):
        from io import StringIO

        path = self.path / "summary.csv"

        buffer = StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=[
            "alpha", "score_feature", "score_random",
            "score_baseline", "pct_feature_gt_random",
        ])
        writer.writeheader()
        writer.writerows(rows)
        content = buffer.getvalue()

        if path.exists():
            if path.read_bytes() != content.encode("utf-8"):
                raise FileExistsError(
                    f"Riepilogo esistente con contenuto diverso: {path}. "
                    "Il file non è stato modificato. "
                    "Usa un nuovo run per conservare entrambe le versioni."
                )
            return path

        with _atomic_output(path) as output:
            output.write(content)

        return path


def model_manifest(model, revision, versions):
    import torch

    cuda = model.device.type == "cuda"
    return {
        "model": MODEL_ID, "model_revision": revision,
        "dtype": str(model.dtype), "device": model.device.type,
        "gpu": torch.cuda.get_device_name(model.device) if cuda else None,
        "cuda": torch.version.cuda if cuda else None, "packages": versions,
    }


def build_prompt(example):
    story = example["story"].replace("\\newline", " ")
    options = example["answer_options"]
    return "\n".join([
        f"Story: {story}", f"Question: {example['question']}",
        *(f"{label}) {options[label]}" for label in LABELS), "Answer:",
    ])


def _inputs(model, tok, text, *, new_tokens=0, sae_work=False):
    enc = tok(text, return_tensors="pt")
    tokens = enc["input_ids"].shape[-1]
    if not tokens:
        return None
    if tokens + new_tokens > model.config.max_position_embeddings:
        raise ValueError("Input oltre il contesto del modello.")
    # Stima prudenziale per attenzione, cache KV e blocchi dell'encoder SAE.
    attention = model.config.num_attention_heads * tokens**2 * 4
    kv = (tokens + new_tokens) * model.config.num_hidden_layers * (
        model.config.num_key_value_heads * model.config.head_dim * 2 * 4
    ) if new_tokens else 0
    encoder = min(tokens, 128) * WIDTH * 4 * 3 if sae_work else 0
    needed = 256 * 1024**2 + attention + kv + encoder
    check_resources("Inferenza", model.device.type, ram=needed, vram=needed)
    return enc.to(model.device)


@contextmanager
def _layer_hook(model, layer, hook):
    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def residuals(model, tok, text, layers, *, sae_work=False):
    import torch

    enc = _inputs(model, tok, text, sae_work=sae_work)
    if enc is None:
        return {}
    captured = {}

    def capture(layer):
        def hook(module, inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captured[layer] = tensor[0, 1:].float()
        return hook

    from contextlib import ExitStack
    with torch.inference_mode(), ExitStack() as stack:
        for layer in layers:
            stack.enter_context(_layer_hook(model, layer, capture(layer)))
        model.model(**enc, use_cache=False)
    return captured


def top_features(sae, h):
    import torch

    if h.shape[0] > 128:
        parts = [top_features(sae, block) for block in h.split(128)]
        return tuple(torch.cat([part[i] for part in parts]) for i in range(2))
    real = torch.relu(h @ sae["W_enc"] + sae["b_enc"])
    return real.topk(K, dim=-1)


def reconstruction(sae, h):
    import torch

    values, ids = top_features(sae, h)
    acts = h.new_zeros((len(h), WIDTH)).scatter_(-1, ids, values)
    prediction = acts @ sae["W_dec"].T + sae["b_dec"]
    fvu = (h - prediction).square().sum() / (h - h.mean(0)).square().sum()
    return {"tokens": len(h), "l0": (values > 0).sum(-1).float().mean().item(),
            "fvu": fvu.item(),
            "cosine": torch.nn.functional.cosine_similarity(h, prediction).mean().item()}


def baseline(model, tok, rows, run):
    import torch

    ids = [tok.encode(" " + label, add_special_tokens=False) for label in LABELS]
    if any(len(x) != 1 for x in ids):
        raise ValueError("Una delle risposte non corrisponde a un singolo token.")
    ids = [x[0] for x in ids]

    def predict(row):
        enc = _inputs(model, tok, row["prompt"])
        with torch.inference_mode():
            logits = model(**enc, use_cache=False, logits_to_keep=1).logits[0, -1, ids].tolist()
        scores = dict(zip(LABELS, logits))
        prediction = max(scores, key=scores.get)
        return {**row, "prediction": prediction, "logits": scores,
                "correct": prediction == row["ground_truth"]}

    results = [run.item(i, lambda row=row: predict(row)) for i, row in enumerate(rows)]
    correct = sum(row["correct"] for row in results)
    output = {"accuracy": correct / len(results), "correct": correct, "n": len(results), "results": results}
    run.save("baseline_mctest.json", output)
    return output


def extract_features(model, tok, sae, rows, run):
    import torch

    def extract(row):
        h = residuals(model, tok, row["prompt"], [LAYER], sae_work=True)[LAYER]
        if len(h) == 0:
            raise ValueError("Prompt troppo corto dopo l'esclusione del primo token.")
        values, ids = top_features(sae, h)
        counts = torch.bincount(ids[values > 0], minlength=WIDTH)
        active = counts.nonzero().flatten()
        return {"tokens": len(h), "ids": active.tolist(), "counts": counts[active].tolist(),
                "last_ids": ids[-1].tolist(), "last_values": values[-1].tolist()}

    counts = torch.zeros(WIDTH, dtype=torch.int64)
    totals = torch.zeros(WIDTH, dtype=torch.float32)
    frequency = torch.zeros(WIDTH, dtype=torch.int64)
    tokens = 0
    for i, row in enumerate(rows):
        item = run.item(i, lambda row=row: extract(row))
        counts[item["ids"]] += torch.tensor(item["counts"], dtype=torch.int64)
        totals[item["last_ids"]] += torch.tensor(item["last_values"], dtype=torch.float32)
        frequency[item["last_ids"]] += torch.tensor(item["last_values"]).gt(0)
        tokens += item["tokens"]
    return counts.float() / tokens, totals / len(rows), frequency.float() / len(rows)


def select_features(density, mean, frequency):
    import torch

    settings = SELECTION_CONFIG
    n = settings["n_features"]

    is_candidate = (
        (density >= settings["prompt_min_density"])
        & (density <= settings["prompt_max_density"])
    )
    eligible = density <= settings["answer_max_density"]

    if is_candidate.sum().item() < n or eligible.sum().item() < n:
        raise ValueError("Feature candidate insufficienti.")

    answer = torch.where(eligible, mean, -1.0).topk(n).indices.tolist()

    generator = torch.Generator(device="cpu").manual_seed(settings["seed"])
    order = torch.randperm(WIDTH, generator=generator)
    prompt = order[is_candidate[order]][:n].tolist()

    return (
        [
            {
                "feature": f,
                "density": density[f].item(),
                "freq_answer": frequency[f].item(),
                "mean_answer": mean[f].item(),
            }
            for f in answer
        ],
        [
            {"feature": f, "density": density[f].item()}
            for f in prompt
        ],
    )


def steer_generate(model, tok, direction, alpha, prompt, res_norm, max_new_tokens=30):
    import torch

    enc = _inputs(model, tok, prompt, new_tokens=max_new_tokens)
    if enc is None:
        raise ValueError("Prompt di steering vuoto.")
    vector = (alpha * res_norm * (direction / direction.norm())).to(model.dtype)

    def steer(module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + vector,) + output[1:]
        return output + vector

    with torch.inference_mode(), _layer_hook(model, LAYER, steer):
        generated = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    return tok.decode(generated[0, enc["input_ids"].shape[-1]:], skip_special_tokens=True)


def max_scores(model, tok, sae, text):
    import torch

    scores = torch.zeros(WIDTH, device=model.device)
    h = residuals(model, tok, text, [LAYER], sae_work=True).get(LAYER)
    if h is not None and len(h):
        values, ids = top_features(sae, h)
        scores.scatter_reduce_(0, ids.flatten(), values.flatten(), reduce="amax", include_self=True)
    return scores.cpu()

def token_activations(model, tok, sae, text, feature_ids):
    """Estrae le attivazioni TopK delle feature target
    per token, escludendo il primo token del testo."""
    import torch

    feature_ids = sorted(set(feature_ids))

    if not feature_ids:
        raise ValueError("Nessuna feature richiesta.")

    if any(not 0 <= f < WIDTH for f in feature_ids):
        raise ValueError("ID feature non valido.")

    # Tokenizzazione coerente con residuals()
    token_ids = tok(
        text,
        return_tensors="pt",
    )["input_ids"][0].tolist()[1:]

    tokens = tok.convert_ids_to_tokens(token_ids)

    # Estrazione delle rappresentazioni interne
    with torch.inference_mode():

        h = residuals(
            model,
            tok,
            text,
            [LAYER],
            sae_work=True,
        ).get(LAYER)

        activations = {}

        if h is None or len(h) == 0:

            assert len(token_ids) == 0

            activations = {
                str(f): [] for f in feature_ids
            }

        else:

            assert len(h) == len(token_ids), \
                "Disallineamento tra token e residual."

            values, ids = top_features(sae, h)

            for f in feature_ids:

                scores = torch.where(
                    ids == f,
                    values,
                    0.0,
                ).amax(dim=-1)

                activations[str(f)] = scores.cpu().tolist()

    return {
        "feature_ids": feature_ids,
        "positions": list(range(1, len(token_ids) + 1)),
        "token_ids": token_ids,
        "tokens": tokens,
        "activations": activations,
    }

def sweep(model, tok, sae, features, run, res_norm, *, max_new_tokens=30):
    import torch

    selected = [item["feature"] for item in features]
    decoder = sae["W_dec"]

    def baseline_scores():
        text = steer_generate(
            model, tok, decoder[:, 0], 0, NEUTRAL, res_norm,
            max_new_tokens=max_new_tokens,
            )
        scores = max_scores(model, tok, sae, text)
        return {"text": text, "scores": {str(f): scores[f].item() for f in selected}}

    reference = run.item("baseline", baseline_scores)

    def measure(f, a):
        direction = torch.randn(decoder.shape[0], generator=torch.Generator(device="cpu").manual_seed(f))
        feature_text = steer_generate(
            model, tok, decoder[:, f], a, NEUTRAL, res_norm,
            max_new_tokens=max_new_tokens,
            )
        random_text = steer_generate(
            model, tok, direction.to(model.device), a, NEUTRAL, res_norm,
            max_new_tokens=max_new_tokens,
            )
        return {"feature": f, "alpha": a, "feature_text": feature_text, "random_text": random_text,
                "score_feature": max_scores(model, tok, sae, feature_text)[f].item(),
                "score_random": max_scores(model, tok, sae, random_text)[f].item(),
                "score_baseline": reference["scores"][str(f)]}

    return [run.item([f, a], lambda f=f, a=a: measure(f, a)) for f in selected for a in ALPHAS]


def summarize(results):
    from statistics import mean

    summaries = []
    for alpha in ALPHAS:
        rows = [r for r in results if r["alpha"] == alpha]
        summary = {k: mean(r[k] for r in rows) for k in (
            "score_feature", "score_random", "score_baseline"
        )}
        summary["alpha"] = alpha
        summary["pct_feature_gt_random"] = 100 * mean(
            r["score_feature"] > r["score_random"] for r in rows
        )
        summaries.append(summary)
    return summaries
