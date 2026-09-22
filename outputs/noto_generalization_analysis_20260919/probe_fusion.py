"""Frozen model representation intervention, for mechanism diagnosis only.

Cross each already-saved static representation with each saved waveform
representation, with equal weight. These artificial combinations are not new
data or repaired-model performance. No fitting or threshold selection occurs.
"""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "TransformerLandslide-main/TransformerLandslide-main"
sys.path.insert(0, str(ROOT))
from src.checkpoint import load_checkpoint

torch.set_num_threads(4)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


@torch.inference_mode()
def main():
    results = {"scope": "Artificial crossed latent representations; diagnostic sensitivity only; not a deployable performance result",
               "weighting": "Each development static representation and each represented station waveform get equal weight in the crossed table",
               "training_updates": 0, "target_holdout_used": False, "results": []}
    for event in ("noto", "Kaikōura"):
        pred_path = ROOT / f"results/cross_event_aligned_20260915/predictions/{event}_development.npz"
        with np.load(pred_path, allow_pickle=False) as a:
            saved = {k: a[k] for k in ("sample_ids", "baseline_logits", "assisted_logits")}
        ids = pd.read_csv(ROOT / f"results/cross_event_aligned_20260915/predictions/{event}_development.csv",
                          usecols=["waveform_record_id"]).waveform_record_id.to_numpy()
        for name in ("baseline", "assisted"):
            cache_path = ROOT / f"results/target_adaptation_aligned_20260915/feature_cache/{event}_{name}.npz"
            cp_path = ROOT / f"checkpoints/nepal_comparison_20260914/{name}/best.pt"
            hashes = {str(p): digest(p) for p in (cache_path, cp_path, pred_path)}
            with np.load(cache_path, allow_pickle=False) as a:
                cache = {k: a[k] for k in a.files}
            np.testing.assert_array_equal(cache["sample_ids"], saved["sample_ids"])
            model = load_checkpoint(cp_path, device="cpu").requires_grad_(False)
            width = cache["waveform_features"].shape[1]
            first = model.mlp[0]
            wave_term = torch.from_numpy(cache["waveform_features"]) @ first.weight[:, :width].T
            static_term = torch.from_numpy(cache["static_features"]) @ first.weight[:, width:].T + first.bias
            n, groups = len(static_term), len(wave_term)
            scores = np.empty((n, groups), dtype=float)
            for g in range(groups):
                for start in range(0, n, 2048):
                    h = static_term[start:start + 2048] + wave_term[g]
                    for layer in list(model.mlp.children())[1:]:
                        h = layer(h)
                    scores[start:start + len(h), g] = model.classifier(h).flatten().numpy()
            reconstructed = scores[np.arange(n), cache["waveform_map"]]
            np.testing.assert_allclose(reconstructed, saved[name + "_logits"], atol=2e-5, rtol=2e-5)
            grand = scores.mean()
            wmean, smean = scores.mean(0), scores.mean(1)
            interaction = scores - smean[:, None] - wmean[None, :] + grand
            total = float(scores.var())
            wvar, svar, ivar = float(wmean.var()), float(smean.var()), float(np.mean(interaction**2))
            np.testing.assert_allclose(total, wvar + svar + ivar, atol=1e-10, rtol=1e-10)
            group_effects = [{"record_id": str(ids[np.flatnonzero(cache["waveform_map"] == i)[0]]),
                              "mean_logit_over_same_static_rows": float(wmean[i]),
                              "centered_waveform_effect": float(wmean[i] - grand)} for i in range(groups)]
            r = {"event": event, "model": name, "n_static_rows": n, "n_waveform_groups": groups,
                 "max_observed_pair_logit_reconstruction_error": float(np.max(np.abs(reconstructed - saved[name + "_logits"]))),
                 "crossed_logit_variance": total, "waveform_main_effect_fraction": wvar / total,
                 "static_main_effect_fraction": svar / total, "interaction_fraction": ivar / total,
                 "waveform_mean_logit_span": float(np.ptp(wmean)), "group_effects": group_effects,
                 "files_sha256": hashes}
            for path, before in hashes.items():
                assert digest(Path(path)) == before
            results["results"].append(r)
            print(json.dumps({k: r[k] for k in ("event", "model", "waveform_main_effect_fraction", "static_main_effect_fraction", "interaction_fraction", "waveform_mean_logit_span")}), flush=True)
    (OUT / "fusion_probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
