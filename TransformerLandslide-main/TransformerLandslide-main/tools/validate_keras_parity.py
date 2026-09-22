"""Optional migration-only verification against the archived source.

Requires TensorFlow solely for this comparison; no production module uses it.
Modern Keras needs an input shape tuple and removal of its disconnected input.
Only those API compatibility fixes are applied to the archived reference.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import tensorflow as tf

from src.annmodel import StaticLandslide
from src.common import PopulationBatchNorm1d, seed_everything
from src.transformermodel import TransformerLandslide


def reference(kind, params):
    filename = "annmodel.py" if kind == "ann" else "transformermodel.py"
    with ZipFile(ROOT / "migration/original_sources.zip") as archive:
        source = archive.read("src/" + filename).decode("utf-8")
    source = source.replace("Input((self.infeatures))", "Input((self.infeatures,))")
    source = source.replace("return keras.Model([inputs, features_only], outputs)",
                            "return keras.Model([inputs, features_only] if self.includeconst else inputs, outputs)")
    scope = {}
    exec(compile(source, "archived/" + filename, "exec"), scope)
    factory = scope["LandslideModel" if kind == "ann" else "lsmodel"](params)
    return factory.build_model()


def copy_array(parameter, values):
    with torch.no_grad():
        parameter.copy_(torch.from_numpy(np.asarray(values).copy()))


def copy_dense(original, current, conv=False):
    kernel, bias = original.get_weights()
    copy_array(current.weight, (kernel[0] if conv else kernel).T)
    copy_array(current.bias, bias)


def transfer(original, current):
    if hasattr(current, "encoders"):
        norms = [layer for layer in original.layers if isinstance(layer, tf.keras.layers.LayerNormalization)]
        attentions = [layer for layer in original.layers if isinstance(layer, tf.keras.layers.MultiHeadAttention)]
        convs = [layer for layer in original.layers if isinstance(layer, tf.keras.layers.Conv1D)]
        for index, encoder in enumerate(current.encoders):
            for old, new in zip(norms[index * 2:index * 2 + 2], [encoder.norm1, encoder.norm2]):
                weight, bias = old.get_weights()
                copy_array(new.weight, weight)
                copy_array(new.bias, bias)
            weights = attentions[index].get_weights()
            for offset, projection in enumerate([encoder.attention.query, encoder.attention.key, encoder.attention.value]):
                kernel, bias = weights[2 * offset:2 * offset + 2]
                copy_array(projection.weight, kernel.reshape(kernel.shape[0], -1).T)
                copy_array(projection.bias, bias.reshape(-1))
            kernel, bias = weights[-2:]
            copy_array(encoder.attention.output.weight, kernel.reshape(-1, kernel.shape[-1]).T)
            copy_array(encoder.attention.output.bias, bias)
            copy_dense(convs[2 * index], encoder.ff1, True)
            copy_dense(convs[2 * index + 1], encoder.ff2, True)
    if hasattr(current, "const_tower"):
        copy_dense(original.get_layer("CN_0"), current.const_tower.input_layer)
        for index, block in enumerate(current.const_tower.blocks, start=1):
            copy_dense(original.get_layer(f"CN_{index}"), block[0])
        old_bns = [layer for layer in original.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
        new_bns = [layer for layer in current.const_tower.modules() if isinstance(layer, PopulationBatchNorm1d)]
        for old, new in zip(old_bns, new_bns):
            for values, parameter in zip(old.get_weights(),
                                         [new.weight, new.bias, new.running_mean, new.running_var]):
                copy_array(parameter, values)
        if hasattr(current, "const_output"):
            copy_dense(original.get_layer("constpart"), current.const_output)
    remaining = [layer for layer in original.layers if isinstance(layer, tf.keras.layers.Dense)
                 and not layer.name.startswith("CN_") and layer.name != "constpart"]
    targets = ([layer for layer in current.mlp if isinstance(layer, torch.nn.Linear)]
               if hasattr(current, "mlp") else []) + [current.classifier]
    if len(remaining) != len(targets):
        raise AssertionError("Dense-layer mapping is incomplete.")
    for old, new in zip(remaining, targets):
        copy_dense(old, new)


def run():
    torch.set_num_threads(2)
    seed_everything(71)
    tf.random.set_seed(71)
    params = json.loads((ROOT / "params/paramsCombined.json").read_text())["modelparam"]
    params.update(timewindow=19, constwidth=6, constdepth=2, outfeatures=7, mlpunits=[8, 4],
                  trdropoutratio=0.0, dropoutratio=0.0, mlpdroupoutratio=0.0,
                  attention_chunk_size=7, headsize=1, num_heads=2)
    rng = np.random.default_rng(71)
    wave = rng.normal(size=(5, 19, 3)).astype("float32")
    static = rng.normal(size=(5, 5)).astype("float32")
    results = []
    variants = [("ann_bn", "ann", True, True), ("ann_dropout", "ann", True, False),
                ("waveform_only", "transformer", False, False),
                ("combined_bn", "transformer", True, True),
                ("combined_dropout", "transformer", True, False)]
    for name, kind, include, bn in variants:
        p = {**params, "includeconst": include, "batchnormalization": bn}
        old = reference(kind, p)
        new = (StaticLandslide if kind == "ann" else TransformerLandslide)(p).eval()
        transfer(old, new)
        array = static if kind == "ann" else wave
        tx = tf.convert_to_tensor(array)
        with tf.GradientTape() as tape:
            tape.watch(tx)
            inputs = [tx, tf.convert_to_tensor(static)] if kind != "ann" and include else tx
            expected = old(inputs, training=False)
        expected_gradient = tape.gradient(expected, tx).numpy()
        px = torch.tensor(array, requires_grad=True)
        output = new.predict_proba(px, torch.from_numpy(static)) if kind != "ann" and include else new.predict_proba(px)
        gradient = torch.autograd.grad(output.sum(), px)[0].detach().numpy()
        np.testing.assert_allclose(output.detach().numpy(), expected.numpy(), atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(gradient, expected_gradient, atol=3e-6, rtol=3e-4)
        old_count = sum(int(np.prod(value.shape)) for value in old.trainable_weights)
        new_count = sum(value.numel() for value in new.parameters())
        assert old_count == new_count, (old_count, new_count)
        record = {"variant": name, "trainable_parameters": new_count,
                  "max_probability_error": float(np.max(np.abs(output.detach().numpy() - expected.numpy()))),
                  "max_input_gradient_error": float(np.max(np.abs(gradient - expected_gradient)))}
        if bn:
            new.train()
            actual_train = new.predict_proba(px, torch.from_numpy(static)) if kind != "ann" else new.predict_proba(px)
            expected_train = old(inputs, training=True)
            np.testing.assert_allclose(actual_train.detach().numpy(), expected_train.numpy(), atol=5e-6, rtol=5e-5)
            old_bns = [layer for layer in old.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
            new_bns = [layer for layer in new.modules() if isinstance(layer, PopulationBatchNorm1d)]
            for old_bn, new_bn in zip(old_bns, new_bns):
                np.testing.assert_allclose(old_bn.moving_mean.numpy(), new_bn.running_mean.numpy(), atol=1e-6)
                np.testing.assert_allclose(old_bn.moving_variance.numpy(), new_bn.running_var.numpy(), atol=1e-6)
            record["training_batchnorm_output_error"] = float(
                np.max(np.abs(actual_train.detach().numpy() - expected_train.numpy())))
        print(json.dumps(record), flush=True)
        results.append(record)
    return {"tensorflow": tf.__version__, "torch": str(torch.__version__), "variants": results,
            "scope": "Equal copied weights; outputs, input gradients, BN updates, trainable counts. Not optimizer-trajectory equality."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "migration/parity_results.json")
    args = parser.parse_args()
    results = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
