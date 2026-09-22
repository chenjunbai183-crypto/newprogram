"""E2 paired Cheap-12 and Waveform-Base, with existing Cheap-14/GPET reused."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.checkpoint import read_checkpoint
from src.common import seed_everything
from src.dataset_bundle import STATIC_FEATURES
from src.paper_ablation import CachedTraining, WithoutProxies, encode_bank, load_ablation
from src.paper_experiments import DATA, EVENTS, OUTPUT, SPLITS, archive, get_unit, now, read, sha, write
from src.traintransformer import _run_epoch, make_optimizer


@torch.inference_mode()
def predict(model, bank, mapping, raw, device):
    model.eval()
    outputs = []
    for start in range(0, len(raw), 256):
        covars = torch.tensor(raw[start:start+256], device=device)
        encoded = bank[torch.as_tensor(mapping[start:start+256], dtype=torch.long, device=device)] if model.waveform else None
        outputs.append(model(covars, encoded).sigmoid().flatten().cpu().numpy())
    return np.concatenate(outputs)


def train_unit(split, event):
    d = get_unit(split, event, load_expert_answers=False)
    dest = OUTPUT/"ablations"/f"split_{split}"/event
    if all((dest/name/"receipt.json").exists() for name in ("Cheap-12", "Waveform-Base")):
        return
    rows = d["selected"]["row_indices"]
    lookup = {int(r): i for i, r in enumerate(rows)}
    positions = {k:np.array([lookup[int(r)] for r in v]) for k,v in d["rowsets"].items() if k.startswith("classifier_")}
    opt, val = positions["classifier_optimization"], positions["classifier_selection"]
    raw, labels = np.asarray(d["raw"][rows]), d["selected"]["labels"].astype(np.float32)
    mapping = np.load(DATA/event/"waveform_index.npy", mmap_mode="r")
    waves = np.load(DATA/event/"waveform_bank.npy", mmap_mode="r")
    protocol = read(d["expert_dir"]/"protocol.json")
    params = deepcopy(protocol["classifier_settings"]["modelparam"])
    params["static_preprocessing"] = dict(mode="robust_asinh", feature_names=list(STATIC_FEATURES))
    donor = read_checkpoint(protocol["source_checkpoint"])
    encoder_state = {k.removeprefix("encoders."):v for k,v in donor["model_state_dict"].items() if k.startswith("encoders.")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for waveform, name in ((False, "Cheap-12"), (True, "Waveform-Base")):
        folder = dest/name
        if (folder/"receipt.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        seed_everything(420)
        model = WithoutProxies(params, waveform)
        model.modelparam["static_preprocessing"] = model.const_tower.input_scaler.fit(raw[opt])
        if waveform:
            model.encoders.load_state_dict(encoder_state)
        model.to(device).eval()
        bank = encode_bank(model, waves, device) if waveform else torch.zeros((len(waves),1),device=device)
        wrapper = CachedTraining(model, bank)
        ds = {k:TensorDataset(torch.from_numpy(np.asarray(mapping[rows[p]]).copy()),
                              torch.from_numpy(raw[p]), torch.from_numpy(labels[p,None])) for k,p in positions.items()}
        seed_everything(420)
        loader = DataLoader(ds["classifier_optimization"], batch_size=16, shuffle=True,
                            generator=torch.Generator().manual_seed(420), num_workers=0)
        valid = DataLoader(ds["classifier_selection"], batch_size=16, shuffle=False, num_workers=0)
        optimizer, scheduler = make_optimizer(model)
        best, best_epoch, history = np.inf, -1, []
        write(folder/"protocol_lock.json", dict(created_utc=now(), event=event, split=split, seed=420,
             epochs=20, batch_size=16, model=name, optimization_rows=len(opt), validation_rows=len(val),
             row_split_sha256=sha(d["expert_dir"]/"split_rows.npz"), source_sha256=sha(protocol["source_checkpoint"]),
             initialization="seed-420 original 14-input model; remove two first-layer columns only; Cheap also removes waveform columns",
             encoder_frozen=True, waveform=waveform, selection="minimum original classifier_selection BCE",
             validation_is_spatial=False, final_labels_accessed=False,
             limitation="matches legacy base training; DB internal checkpoint selection was stratified random, not spatial"))
        for epoch in range(20):
            logs = _run_epoch(wrapper, loader, device, False, optimizer, scheduler)
            logs.update({"val_"+k:v for k,v in _run_epoch(wrapper, valid, device, False).items()})
            history.append(logs)
            if logs["val_loss"] < best:
                best, best_epoch = logs["val_loss"], epoch
                torch.save(dict(modelparam=model.modelparam, waveform=waveform,
                                state_dict=model.state_dict(), epoch=epoch), folder/"best.pt")
            write(folder/"progress.json", dict(epoch=epoch+1, epochs=20, best_epoch=best_epoch+1,
                  elapsed_seconds=time.perf_counter()-started, latest=logs))
            write(folder/"history.json", history)
            if (epoch+1)%5 == 0:
                print(f"ABLATION {split} {event} {name} {epoch+1}/20 val_BCE={best:.6f}", flush=True)
        model = load_ablation(folder/"best.pt", device)
        bank = encode_bank(model, waves, device) if waveform else bank
        for key, evaluation_rows in (("frozen_predictions",d["test"]["row_indices"]),
                                     ("frozen_pool_predictions",d["pool"]["row_indices"])):
            p = predict(model,bank,mapping[evaluation_rows],np.asarray(d["raw"][evaluation_rows]),device)
            np.savez_compressed(folder/f"{key}.npz", row_indices=evaluation_rows, probabilities=p)
        write(folder/"receipt.json", dict(model=name,event=event,split=split,epochs=20,
              best_epoch=best_epoch+1, selected_bce=float(best), training_seconds=time.perf_counter()-started,
              final_labels_accessed=False, frozen_utc=now(), predictions_sha256=sha(folder/"frozen_predictions.npz")))
        print(f"ABLATION FROZEN {split} {event} {name}", flush=True)
        del model, wrapper, bank, optimizer, scheduler
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",type=int,choices=SPLITS)
    parser.add_argument("--event",choices=EVENTS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for split in ([args.split] if args.split else SPLITS):
        for event in ([args.event] if args.event else EVENTS):
            train_unit(split,event)


if __name__=="__main__":
    main()
