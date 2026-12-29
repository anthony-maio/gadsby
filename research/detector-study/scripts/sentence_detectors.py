"""Score frozen inputs and outputs after training. Run smaug on Colab or roberta locally."""

import hashlib
import json
import sys
from pathlib import Path


def smaug(cpu_tables=False):
    import importlib
    from unittest.mock import patch

    import numpy as np
    import torch
    from smaug_setup import REV, verify
    from transformers import AutoModel, AutoTokenizer

    verify()
    opts = {"local_files_only": True, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained("./smaug", **opts)
    model = AutoModel.from_pretrained("./smaug", dtype=torch.bfloat16, **opts)
    if cpu_tables:
        # Fetch only the requested rows from the two large, frozen vocabulary
        # matrices. Keep the Gemma scale and all encoder arithmetic on the GPU.
        class Lookup(torch.nn.Module):
            def __init__(self, layer):
                super().__init__()
                assert type(layer).__name__ == "Gemma4TextScaledWordEmbedding"
                self.table = layer.weight.detach().cpu()
                self.register_buffer("scale", layer.embed_scale.to(self.table.dtype))

            def forward(self, ids):
                return (
                    torch.nn.functional.embedding(ids.cpu(), self.table).to(ids.device) * self.scale
                )

        for name in ("embed_tokens", "embed_tokens_per_layer"):
            setattr(model.encoder, name, Lookup(getattr(model.encoder, name)))
    model = model.cuda().eval()
    scoring = importlib.import_module(type(model).__module__.rsplit(".", 1)[0] + ".scoring")

    @torch.inference_mode()
    def predict(raw, interval):
        cache = []
        original = model._token_probs

        def capture(*args, **kwargs):
            values = original(*args, **kwargs)
            cache.append(values)
            return values

        with patch.object(model, "_token_probs", capture):
            response = model.analyze(raw, tokenizer, batch_size=2)
        text = response.pop("text_scored")
        assert not response["truncated"] and not response["short"]
        [(prob, priors, offsets)] = cache
        prep = scoring.prepare({"probs": prob, "segp": priors, "offsets": offsets}, text)
        dec = scoring.decode_prepared([prep], model.config.scoring_params, with_marginals=True)[0]
        assert dec["verdict"] == response["verdict"]
        left, right = interval
        parts = [scoring.norm_text(v) for v in (raw[:left], raw[left:right], raw[right:])]
        assert " ".join(s for s in parts if s) == text
        a = len(parts[0]) + int(bool(parts[0]))
        b = a + len(parts[1])
        mid = np.mean(offsets, axis=1)
        mask = (mid >= a) & (mid < b)
        assert mask.any() and text[a:b] == parts[1]
        vals = dec["marginals"][mask].astype(np.float64)
        response["marked_score"] = float(vals[:, 1:].sum(1).mean())
        response["marked_interval"] = [a, b]
        response["revision"] = REV
        response["marked_flagged"] = any(
            s["label"] != "human" and min(s["end"], b) > max(s["start"], a)
            for s in response["segments"]
        )
        return response

    return predict


def main():
    which = sys.argv[1]
    docs = Path(sys.argv[2])
    out = Path(sys.argv[3])
    if which == "smaug":
        predict = smaug(cpu_tables="--cpu-tables" in sys.argv[4:])
    else:
        assert which == "roberta"
        from open_detector_probe import MODELS, roberta

        path = Path(sys.argv[4])
        assert path.name == MODELS[which][1]
        predict_doc = roberta(path)

        def predict(raw, interval):
            return {**predict_doc(raw), "revision": path.name}

    with out.open("x") as f:
        for i, line in enumerate(docs.read_text(encoding="utf8").splitlines(), 1):
            row = json.loads(line)
            h = hashlib.sha256(row["text"].encode()).hexdigest()
            pred = predict(row["text"], row["interval"])
            f.write(json.dumps({"sha256": h, **pred}, allow_nan=False) + "\n")
            if i % 16 == 0:
                f.flush()
                print("Scored", i, flush=True)
    print("DONE", i, hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
