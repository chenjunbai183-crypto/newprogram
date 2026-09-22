"""Linear, binary Brier-cost adaptation of MILD (arXiv:2604.27723v2, Sec. 5.3).

The published reward-weighted, expert-specific-margin logistic surrogate is
retained. The hypothesis class is linear on the legal cheap representation.
Brier replaces classification error and mean shared-map cost replaces an
independent expert fee. This is an explicit adaptation, not an author-code
reproduction, and it does not solve a group activation objective.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def objective(theta, x, rewards, rho, regularization):
    margin = x @ theta
    loss = (rewards[:, 0] * np.logaddexp(0., margin / rho[0]) +
            rewards[:, 1] * np.logaddexp(0., -margin / rho[1])).mean()
    weights = theta.copy()
    weights[-1] = 0.
    residual = (rewards[:, 0] * expit(margin / rho[0]) / rho[0] -
                rewards[:, 1] * expit(-margin / rho[1]) / rho[1])
    return loss + regularization * np.dot(weights, weights), (
        x.T @ residual / len(x) + 2 * regularization * weights)


class MildLinear:
    def __init__(self, margin_scale=1., regularization=.001):
        self.margin_scale, self.regularization = margin_scale, regularization

    def transform(self, x):
        return np.column_stack([np.clip((x-self.center)/self.scale, -4., 4.), np.ones(len(x))])

    def fit(self, x, cheap_loss, expert_loss, extra_cost):
        q25, self.center, q75 = np.quantile(x, [.25, .5, .75], axis=0)
        self.scale = np.where(q75-q25 > 1e-12, q75-q25, 1.)
        # For two experts, each expert's reward is the other expert's cost.
        rewards = np.column_stack([expert_loss + extra_cost, cheap_loss])
        mass = np.maximum(rewards.sum(0), 1e-12)
        rho = np.cbrt(mass)
        self.rho = self.margin_scale * rho / rho.mean()
        z = self.transform(x)
        result = minimize(objective, np.zeros(z.shape[1]),
            args=(z, rewards, self.rho, self.regularization), method="L-BFGS-B", jac=True,
            options=dict(maxiter=500, ftol=1e-11, gtol=1e-7))
        self.theta = result.x
        self.fit_status = dict(success=bool(result.success), message=str(result.message),
                               iterations=int(result.nit), objective=float(result.fun))
        if not result.success or not np.isfinite(self.theta).all():
            raise RuntimeError(self.fit_status)
        return self

    def predict(self, x):
        return self.transform(x) @ self.theta
