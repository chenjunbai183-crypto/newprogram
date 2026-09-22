"""Compute fixed-call post-selection ceilings from saved OOF predictions only."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/original_student_gain_20260921"
DEST = SOURCE / "post_selection_oracle"


def metrics(y, p):
    return {
        "brier": float(np.mean((y - p) ** 2)),
        "auc": float(roc_auc_score(y, p)),
        "f1": float(f1_score(y, p > 0.5)),
        "accuracy": float(accuracy_score(y, p > 0.5)),
        "recall": float(recall_score(y, p > 0.5)),
    }


def masses(y, s, e, c):
    g = (y - s) ** 2 - (y - e) ** 2
    return g, {
        "harm_count": int(np.sum(c & (g < 0))),
        "positive_count": int(np.sum(c & (g > 0))),
        "tie_count": int(np.sum(c & (g == 0))),
        "HR_among_called": float(np.mean(g[c] < 0)),
        "harm_rate_all_N": float(np.mean(c & (g < 0))),
        "HM": float(np.maximum(-g[c], 0).sum() / len(y)),
        "PGM": float(np.maximum(g[c], 0).sum() / len(y)),
    }


def main():
    results = {}
    saved = json.loads((SOURCE / "comparison.json").read_text(encoding="utf-8"))
    for event in ("noto", "Kaikōura"):
        path = SOURCE / event / "oof_predictions.npz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            a = {k: archive[k].copy() for k in archive.files}
        y, s, routed, live = [a[k].astype(np.float64) for k in
                              ("labels", "student", "routed", "expert_live")]
        c = a["called"]
        n = len(y)
        assert c.dtype == bool and c.shape == (n,) and c.any()
        assert np.isin(y, [0, 1]).all()
        assert all(v.shape == (n,) and np.isfinite(v).all()
                   and ((v >= 0) & (v <= 1)).all() for v in (s, routed, live))
        assert len(np.unique(a["sample_ids"])) == n
        assert len(np.unique(a["row_indices"])) == n
        assert set(a["fold_id"].tolist()) == {0, 1, 2, 3}
        np.testing.assert_array_equal(routed[~c], s[~c])
        np.testing.assert_allclose(routed[c], live[c], atol=1e-7, rtol=0)
        # The selected execution and all-expert execution can differ by one
        # float32 ULP. Use the actual selected execution to audit the real router.
        e = live.copy()
        e[c] = routed[c]
        g, values = masses(y, s, e, c)
        oracle = np.where(c & (g > 0), e, s)
        scores = {"student": metrics(y, s), "current_routing": metrics(y, routed),
                  "all_expert": metrics(y, live), "oracle_post_selection": metrics(y, oracle)}
        for method, key in (("original_static_12_plus_2", "student"),
                            ("gain_mean_routing_12_plus_2", "current_routing"),
                            ("all_expert", "all_expert")):
            old = next(r for r in saved if r["event"] == event and r["method"] == method)
            for metric in ("brier", "auc", "f1", "recall"):
                np.testing.assert_allclose(scores[key][metric], old[metric], atol=1e-12, rtol=0)
        bs, br, bo = [scores[k]["brier"] for k in ("student", "current_routing", "oracle_post_selection")]
        np.testing.assert_allclose(br - bo, values["HM"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(bs - bo, values["PGM"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(bs - br, values["PGM"] - values["HM"], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(oracle[~c], s[~c])
        np.testing.assert_allclose((y - oracle) ** 2,
            np.where(c, np.minimum((y-s)**2, (y-e)**2), (y-s)**2), atol=1e-15, rtol=0)
        sensitivity = {}
        for key in ("expert_live", "expert_reference"):
            _, alternative = masses(y, s, a[key].astype(np.float64), c)
            sensitivity[key] = alternative
        fold_metrics = []
        for fold in range(4):
            mask = a["fold_id"] == fold
            _, v = masses(y[mask], s[mask], e[mask], c[mask])
            fold_metrics.append({"fold": fold, "N": int(mask.sum()),
                                 "called": int(c[mask].sum()), **v})
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        results[event] = {
            "source": str(path), "sha256": digest, "N": n, "called": int(c.sum()),
            "call_fraction": float(c.mean()), **values,
            "net_gain": bs - br, "HM_relative_current_brier": values["HM"] / br,
            "HM_over_PGM": values["HM"] / values["PGM"], "metrics": scores,
            "max_called_vs_all_expert_probability_difference": float(np.max(np.abs(routed[c]-live[c]))),
            "sensitivity_to_expert_array": sensitivity, "folds": fold_metrics,
            "verification": "passed: saved metrics, row identity uniqueness, unchanged uncalled predictions, oracle minimum, all three mass identities, source unchanged",
        }
    DEST.mkdir(exist_ok=True)
    report = {
        "definitions": {
            "loss": "binary Brier (y-p)^2, float64 arithmetic",
            "g_i": "loss(student)-loss(actual called expert output)",
            "C": "original saved called mask; never reselected",
            "HR": "count(i in C with g_i < 0)/|C|; all-N variant also saved",
            "HM": "sum over C max(-g_i,0)/N",
            "PGM": "sum over C max(g_i,0)/N",
            "oracle": "on C select lower-Brier student/expert; outside C retain student; ties retain student",
            "classification": "strict p > 0.5; Oracle AUC and F1 evaluated on the Brier-selected probabilities",
            "scope": "pooled existing 4-fold spatial OOF development results; label-aware diagnostic ceiling, no training, no new holdout evaluation",
            "cost": "original expert calls fixed; no expert-call savings from rejecting outputs; practical arbitrator overhead not estimated",
        }, "events": results,
    }
    (DEST / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 固定调用集合的调用后 Oracle 仲裁上限", "",
        "仅使用两地已有 oof_predictions.npz；保留 called 掩码。Brier=(y-p)^2，g=学生损失−实际调用后专家损失。HR=受损调用点数/调用点数；HM=Σ_C max(−g,0)/N；PGM=Σ_C max(g,0)/N。", "",
        "Oracle 在已调用点中依真实标签选择 Brier 较低的学生/专家输出，未调用点保留学生。四折全部 OOF 点合并统计。", "",
        "|地区|N|调用数|受损调用数|HR|受损点/N|HM|PGM|净收益 PGM−HM|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for event, r in results.items():
        lines.append(f"|{event}|{r['N']}|{r['called']}|{r['harm_count']}|{r['HR_among_called']:.4%}|{r['harm_rate_all_N']:.4%}|{r['HM']:.9f}|{r['PGM']:.9f}|{r['net_gain']:.9f}|")
    lines += ["", "|地区|输出方案|Brier↓|AUC|F1|ACC|Recall|", "|---|---|---:|---:|---:|---:|---:|"]
    for event, r in results.items():
        for method, scores in r["metrics"].items():
            lines.append(f"|{event}|{method}|" + "|".join(f"{scores[k]:.9f}" for k in ("brier", "auc", "f1", "accuracy", "recall")) + "|")
    lines += ["", "已核验：当前路由 Brier−Oracle Brier=HM；学生 Brier−Oracle Brier=PGM；学生 Brier−当前路由 Brier=PGM−HM。原报告 Brier/AUC/F1/Recall 全部复算一致。", "",
        "能登实际选中执行与全专家执行概率最多相差一个 float32 ULP，因此主结果在 C 内采用 routed 中保存的实际专家输出；results.json 同时记录 expert_live、expert_reference 的敏感性计算。", "",
        "Oracle 使用真实标签，仅是固定 C 且只能选学生/专家两种输出的 Brier 上限；不是可部署结果，也不是任意融合模型的普遍上限。AUC/F1 是该 Brier Oracle 的附带指标，非分别优化的上限。调用已发生，拒绝专家输出不会退还调用成本。现有区域为曾使用的空间开发验证区，未访问最终保留区。", "",
        "精确数值、每折分解、源文件 SHA-256 和核验信息见 results.json。复现：D:/code/new-real/.venv/Scripts/python.exe tools/report_post_selection_oracle.py。"]
    (DEST / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
