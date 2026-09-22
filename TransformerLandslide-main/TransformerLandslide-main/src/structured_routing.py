"""Shared-cost, ranking-aware routing between two frozen prediction arms.

Online API: StructuredRouter.plan(PreCallBatch, predicted_mean_gain, SharedCost).
No label or unexecuted expert probability enters that API. Training utilities
explicitly operate on offline paired predictions. No blended output is trained.
"""
from dataclasses import dataclass
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .harm_routing import SealedPlan, execute_sealed, readonly


VARIANTS = ("structured", "independent_rank", "amortized_cost", "no_interaction", "brier_only")


@dataclass(frozen=True)
class StructuredPlan:
    called: np.ndarray
    group_ids: np.ndarray
    group_probability: np.ndarray
    row_probability: np.ndarray
    mean_gain: np.ndarray
    modeled_cost_ms: float

    def __post_init__(self):
        n = len(self.called)
        if np.asarray(self.called).dtype != bool or np.asarray(self.called).shape != (n,):
            raise ValueError("A plan needs a Boolean call vector.")
        for key in ("group_probability", "row_probability", "mean_gain"):
            value = np.asarray(getattr(self, key))
            if value.shape != (n,) or not np.isfinite(value).all():
                raise ValueError("Invalid row-aligned plan field.")
            if key != "mean_gain" and ((value < 0).any() or (value > 1).any()):
                raise ValueError("Invalid gate probability.")
        if not np.isfinite(self.modeled_cost_ms) or self.modeled_cost_ms < 0:
            raise ValueError("Invalid plan cost.")
        for key in ("called", "group_ids", "group_probability", "row_probability", "mean_gain"):
            object.__setattr__(self, key, readonly(getattr(self, key)))


def seal_structured_plan(path, batch, plan):
    """Persist immutable pre-call decisions before an executor can run."""
    path = Path(path)
    if not np.array_equal(plan.group_ids, batch.shared_group_ids):
        raise ValueError("Plan group identity mismatch.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, sample_ids=batch.sample_ids, called=plan.called,
            group_ids=plan.group_ids, q=plan.group_probability, r=plan.row_probability,
            mean_gain=plan.mean_gain, modeled_cost_ms=plan.modeled_cost_ms)
    return SealedPlan(path, sha256(path.read_bytes()).hexdigest())


def execute_hard_plan(batch, sealed, expert_callback):
    executed = execute_sealed(batch, sealed, expert_callback)
    final = batch.student.copy()
    final[executed.called] = executed.expert[executed.called]
    return executed, final


def _distribution(values):
    return [float(np.mean(values)), float(np.std(values)), *np.quantile(values, [.1, .5, .9]).tolist()]


def cheap_set_inputs(batch, mean_gain, cost):
    """Build label-free features from exactly this complete deployment batch.

    Group identities are only used for pooling, never a learned identity feature.
    The historical 25 features may include the documented unlabeled map context.
    """
    mu = np.asarray(mean_gain, dtype=float)
    n = len(batch.student)
    if n == 0 or mu.shape != (n,) or not np.isfinite(mu).all():
        raise ValueError("Expected a nonempty aligned finite gain prior.")
    names, index = np.unique(batch.shared_group_ids, return_inverse=True)
    setup = np.array([cost.setup(g) for g in names], dtype=np.float32)
    cref = cost.total(np.ones(n, dtype=bool), batch.shared_group_ids)
    counts = np.bincount(index, minlength=len(names))
    group_features = []
    for g, count in enumerate(counts):
        mask = index == g
        group_features.append([np.log1p(count) / 10, count / n, setup[g] / cref,
            *_distribution(batch.student[mask]), float(mu[mask].mean()), float(mu[mask].std())])
    return dict(x=np.column_stack((batch.features, mu)).astype(np.float32),
        index=index.astype(np.int64), groups=names,
        group_features=np.asarray(group_features, dtype=np.float32),
        region_features=np.asarray([np.log1p(n) / 10, *_distribution(batch.student)], dtype=np.float32),
        setup=setup, row_cost=np.full(n, cost.row_ms, np.float32), cref=float(cref),
        mu=mu.astype(np.float32), counts=counts)


def tensor_inputs(inputs):
    return {key: torch.from_numpy(inputs[key].copy()) for key in
            ("x", "index", "group_features", "region_features", "setup", "row_cost", "mu")}


class PolicyNetwork(nn.Module):
    def __init__(self, center, scale, hidden=24, independent=False, minimum_gain=.01, prior_scale=.05):
        super().__init__()
        if hidden < 1 or prior_scale <= 0:
            raise ValueError("Invalid policy size or prior scale.")
        self.independent = independent
        self.minimum_gain, self.prior_scale = minimum_gain, prior_scale
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.encoder = nn.Sequential(nn.Linear(26, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        if not independent:
            self.group_head = nn.Sequential(nn.Linear(hidden + 10 + 6, 16), nn.SiLU(), nn.Linear(16, 1))
            nn.init.zeros_(self.group_head[-1].weight)
            nn.init.constant_(self.group_head[-1].bias, 2.2)
        self.row_head = nn.Sequential(nn.Linear(hidden if independent else 2 * hidden + 10 + 6, 16),
                                      nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.row_head[-1].weight)
        nn.init.zeros_(self.row_head[-1].bias)

    def forward(self, data, gate_temperature=1.):
        if gate_temperature <= 0:
            raise ValueError("Positive gate temperature required.")
        h = self.encoder((data["x"] - self.center) / self.scale)
        index, g = data["index"], len(data["setup"])
        if self.independent:
            q = h.new_ones(g)
            local = h
        else:
            pooled = h.new_zeros((g, h.shape[1])).index_add(0, index, h)
            pooled = pooled / torch.bincount(index, minlength=g).clamp_min(1)[:, None]
            context = torch.cat((pooled, data["group_features"], data["region_features"].expand(g, -1)), dim=1)
            q = torch.sigmoid(self.group_head(context).flatten() / gate_temperature)
            local = torch.cat((h, context[index]), dim=1)
        prior_logit = (data["mu"] - self.minimum_gain) / self.prior_scale
        r = torch.sigmoid((self.row_head(local).flatten() + prior_logit) / gate_temperature)
        return q, r


def joint_call_probability(q, r, groups, positive, negative):
    t = q[groups] * r
    same = groups[positive] == groups[negative]
    joint = torch.where(same, q[groups[positive]] * r[positive] * r[negative], t[positive] * t[negative])
    return t, joint


def expected_shared_cost(q, r, groups, setup, row_cost, amortized=False):
    """Full groups only. Empty activated groups incur no encoding cost."""
    t = q[groups] * r
    if amortized:
        counts = torch.bincount(groups, minlength=len(q)).clamp_min(1)
        return ((row_cost + setup[groups] / counts[groups]) * t).sum()
    # Product per complete group is exact, including r=0 and r=1, and differentiable.
    active = torch.stack([1 - torch.prod(1 - r[groups == g]) for g in range(len(q))])
    return (setup * q * active).sum() + (row_cost * t).sum()


def pair_coefficients(student, expert, positive, negative, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive finite rank temperature required.")
    s, e = student, expert
    l00 = F.softplus((s[negative] - s[positive]) / temperature)
    l10 = F.softplus((s[negative] - e[positive]) / temperature)
    l01 = F.softplus((e[negative] - s[positive]) / temperature)
    l11 = F.softplus((e[negative] - e[positive]) / temperature)
    return l00, l10 - l00, l01 - l00, l11 - l10 - l01 + l00


class StratifiedPairs:
    """Uniform global pair objective with explicit within/cross-group strata.

    Every stratum is sampled uniformly with replacement. Each pair's weight is
    (number of population pairs in stratum / all pairs) / sampled stratum size.
    Thus oversampling scarce within-group comparisons does not change the loss.
    """
    def __init__(self, labels, groups):
        y, groups = np.asarray(labels), np.asarray(groups)
        if y.shape != groups.shape or y.ndim != 1 or not np.isin(y, [0, 1]).all():
            raise ValueError("Binary labels and aligned groups required.")
        names = np.unique(groups)
        self.pos = [np.flatnonzero((y == 1) & (groups == g)) for g in names]
        self.neg = [np.flatnonzero((y == 0) & (groups == g)) for g in names]
        self.strata = []
        self.total = int((y == 1).sum()) * int((y == 0).sum())
        if self.total == 0:
            raise ValueError("Ranking training requires both classes; do not silently replace the objective.")
        for same in (True, False):
            cells = [(i, j, len(p) * len(n)) for i, p in enumerate(self.pos)
                     for j, n in enumerate(self.neg) if (i == j) == same and len(p) and len(n)]
            if cells:
                counts = np.array([c[2] for c in cells], dtype=float)
                self.strata.append((cells, counts / counts.sum(), int(counts.sum())))

    def sample(self, count, rng):
        if count < len(self.strata):
            raise ValueError("Need at least one sampled pair per nonempty stratum.")
        positives, negatives, weights = [], [], []
        for k, (cells, probabilities, population) in enumerate(self.strata):
            size = count // len(self.strata) + int(k < count % len(self.strata))
            choices = rng.choice(len(cells), size=size, p=probabilities)
            p, n = np.empty(size, np.int64), np.empty(size, np.int64)
            for cell in np.unique(choices):
                selected = np.flatnonzero(choices == cell)
                i, j, _ = cells[cell]
                p[selected] = rng.choice(self.pos[i], size=len(selected))
                n[selected] = rng.choice(self.neg[j], size=len(selected))
            positives.append(p)
            negatives.append(n)
            weights.append(np.full(size, population / self.total / size, np.float32))
        return tuple(torch.from_numpy(np.concatenate(values)) for values in (positives, negatives, weights))


def expected_objective(q, r, data, labels, student, expert, pair, *, beta, cost_weight,
                       rank_temperature=.1, variant="structured"):
    if variant not in VARIANTS or beta < 0 or cost_weight < 0:
        raise ValueError("Invalid objective specification.")
    pos, neg, weights = pair
    t, joint = joint_call_probability(q, r, data["index"], pos, neg)
    brier = ((1 - t) * (labels - student).square() + t * (labels - expert).square()).mean()
    base, left, right, delta = pair_coefficients(student, expert, pos, neg, rank_temperature)
    rank = (weights * (base + t[pos] * left + t[neg] * right
                      + (0 if variant == "no_interaction" else joint * delta))).sum()
    cost = expected_shared_cost(q, r, data["index"], data["setup"], data["row_cost"], variant == "amortized_cost")
    # cost_weight = kappa / N: equivalent to lambda * cost / C_ref,
    # with lambda = kappa * C_ref / N. Units are explicitly Brier/ms.
    loss = brier + (0. if variant == "brier_only" else beta) * rank + cost_weight * cost
    return loss, dict(brier=brier, rank=rank, cost_ms=cost)


class StructuredRouter:
    def __init__(self, model, metadata):
        self.model = model.eval().requires_grad_(False)
        self.metadata = dict(metadata)

    @torch.inference_mode()
    def probabilities(self, batch, mean_gain, cost):
        inputs = cheap_set_inputs(batch, mean_gain, cost)
        q, r = self.model(tensor_inputs(inputs), self.metadata["gate_temperature"])
        return q.numpy()[inputs["index"]], r.numpy()

    def plan(self, batch, mean_gain, cost):
        if len(batch.student) == 0:
            return StructuredPlan(np.zeros(0, bool), batch.shared_group_ids, np.zeros(0), np.zeros(0),
                                  np.zeros(0), 0.)
        q, r = self.probabilities(batch, mean_gain, cost)
        called = (q > self.metadata["group_threshold"]) & (r > self.metadata["row_threshold"])
        return StructuredPlan(called, batch.shared_group_ids, q, r, mean_gain,
                              cost.total(called, batch.shared_group_ids))

    def save(self, path):
        torch.save(dict(metadata=self.metadata, state_dict=self.model.state_dict()), path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        meta, state = saved["metadata"], saved["state_dict"]
        model = PolicyNetwork(state["center"], state["scale"], meta["hidden"],
            meta["variant"] == "independent_rank", meta["minimum_gain"], meta["prior_scale"])
        model.load_state_dict(state, strict=True)
        return cls(model, meta)


def _offline_tensors(batch, labels, expert):
    y, e = np.asarray(labels), np.asarray(expert)
    if (y.shape != batch.student.shape or e.shape != y.shape or not np.isin(y, [0, 1]).all()
            or not np.isfinite(e).all() or (e < 0).any() or (e > 1).any()):
        raise ValueError("Invalid offline training pairs.")
    return tuple(torch.tensor(value, dtype=torch.float32) for value in (y, batch.student, e))


def train_policy(batch, mean_gain, labels, expert, cost, settings, *, variant="structured", validation=None,
                 fixed_selection=None):
    """Train on a complete region; sample ONLY ranking pairs, never cost groups.

    validation: (batch, prior, labels, expert), strictly inside the outer T_k.
    fixed_selection: refit the chosen epoch count and thresholds on the full T_k.
    No outer validation data is accepted by the runner at this stage.
    """
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    inputs = cheap_set_inputs(batch, mean_gain, cost)
    data = tensor_inputs(inputs)
    y, s, e = _offline_tensors(batch, labels, expert)
    center, scale = inputs["x"].mean(0), inputs["x"].std(0)
    scale = np.maximum(scale, .01)
    model = PolicyNetwork(center, scale, settings["hidden"], variant == "independent_rank",
                          settings["minimum_gain"], settings["prior_scale"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    sampler = StratifiedPairs(labels, inputs["index"])
    cost_weight = settings["cost_multiplier"] * cost.kappa / len(labels)
    selection, selected_state = None, None
    trace = []
    epochs = fixed_selection["epochs"] if fixed_selection else settings["epochs"]
    if validation is not None:
        vb, vm, vy, ve = validation
        vin = cheap_set_inputs(vb, vm, cost)
        vd = tensor_inputs(vin)
        vyt, vst, vet = _offline_tensors(vb, vy, ve)
        vp, vn, vw = StratifiedPairs(vy, vin["index"]).sample(settings["validation_pairs"],
                                                            np.random.default_rng(settings["seed"] + 1000))
        vbases = pair_coefficients(vst, vet, vp, vn, settings["rank_temperature"])
        validation_cost_weight = settings["cost_multiplier"] * cost.kappa / len(vy)
    for epoch in range(1, epochs + 1):
        # Refit follows the SAME predeclared annealing trajectory as selection.
        progress = (epoch - 1) / max(1, settings["epochs"] - 1)
        temperature = settings["gate_temperature_start"] * (
            settings["gate_temperature_end"] / settings["gate_temperature_start"]) ** progress
        model.train()
        optimizer.zero_grad(set_to_none=True)
        q, r = model(data, temperature)
        pair = sampler.sample(settings["pairs_per_epoch"], rng)
        loss, components = expected_objective(q, r, data, y, s, e, pair,
            beta=settings["beta"], cost_weight=cost_weight, rank_temperature=settings["rank_temperature"], variant=variant)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite expected routing loss.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if epoch % settings["validation_every"] == 0 or epoch == epochs:
            trace.append(dict(epoch=epoch, gate_temperature=temperature, expected_objective=float(loss.detach()),
                              **{key: float(value.detach()) for key, value in components.items()}))
            if validation is not None:
                model.eval()
                with torch.inference_mode():
                    vq, vr = model(vd, temperature)
                    for tq in ([.5] if variant == "independent_rank" else settings["threshold_grid"]):
                        for tr in settings["threshold_grid"]:
                            mask = (vq[vd["index"]] > tq) & (vr > tr)
                            p = torch.where(mask, vet, vst)
                            brier = float((vyt - p).square().mean())
                            # Evaluate the actual full interaction for ALL ablations.
                            a, b, c, delta = vbases
                            rank = float((vw * (a + mask[vp] * b + mask[vn] * c + (mask[vp] & mask[vn]) * delta)).sum())
                            cost_ms = cost.total(mask.numpy(), vb.shared_group_ids)
                            objective = brier + (0. if variant == "brier_only" else settings["beta"]) * rank + validation_cost_weight * cost_ms
                            candidate = dict(epochs=epoch, group_threshold=float(tq), row_threshold=float(tr),
                                gate_temperature=float(temperature), hard_objective=objective, hard_brier=brier,
                                hard_rank=rank, hard_cost_ms=cost_ms, hard_call_n=int(mask.sum()))
                            if selection is None or (objective, cost_ms, epoch, tq, tr) < (
                                selection["hard_objective"], selection["hard_cost_ms"], selection["epochs"],
                                selection["group_threshold"], selection["row_threshold"]):
                                selection = candidate
                                selected_state = deepcopy(model.state_dict())
    if fixed_selection:
        selection = dict(fixed_selection)
    elif validation is None:
        selection = dict(epochs=epochs, group_threshold=.5, row_threshold=.5, gate_temperature=temperature)
    elif selected_state is not None:
        model.load_state_dict(selected_state)
    # The runner refits T_k at selection['epochs']; the optional selection-run
    # router also keeps weights consistent with its selected thresholds.
    metadata = dict(variant=variant, hidden=settings["hidden"], minimum_gain=settings["minimum_gain"],
        prior_scale=settings["prior_scale"], **selection,
        beta=settings["beta"], rank_temperature=settings["rank_temperature"],
        cost_multiplier=settings["cost_multiplier"], cost_reference_ms=inputs["cref"],
        normalized_lambda_cost=cost_weight * inputs["cref"],
        parameter_count=sum(p.numel() for p in model.parameters()), online_inputs="25 cheap + mean gain + unlabeled set statistics")
    return StructuredRouter(model, metadata), selection, trace
