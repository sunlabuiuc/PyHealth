"""Calibration and inference engine behind the public FavMac predictor.

Implementation based on https://github.com/zlin7/FavMac

Paper:

    Lin, Zhen, Shubhendu Trivedi, Cao Xiao, and Jimeng Sun.
    "Fast Online Value-Maximizing Prediction Sets with Conformal Cost
    Control." ICML 2023. https://arxiv.org/abs/2302.00839
"""

import logging
from collections import deque
from importlib import reload

import numpy as np
import pandas as pd
import tqdm
from scipy.special import expit

from pyhealth.calib.predictionset.favmac import quantiletree

logger = logging.getLogger(__name__)

# Costs are normalized to [0, 1] by summing weights such as 1/K, so a cost that equals the
# target (or the maximum) in exact arithmetic can land a few ulps above it: three false
# positives at weight 0.1 sum to 0.30000000000000004, which is "greater than" 0.3.
_COST_TOLERANCE = 1e-9


class FavMac:
    """Online value-maximizing prediction sets with conformal cost control.

    This is the internal calibration/inference engine backing the
    user-facing :class:`pyhealth.calib.predictionset.FavMac`. It is
    abstract: ``_greedy_sequence`` must be supplied by a subclass (see
    :class:`FavMac_GreedyRatio`, the concrete class the public wrapper
    actually uses). Costs, values, and their proxies must be normalized
    so cost lies in ``[0, C_max]`` before being passed in here.

    Paper:
        Lin, Zhen, Shubhendu Trivedi, Cao Xiao, and Jimeng Sun. "Fast
        Online Value-Maximizing Prediction Sets with Conformal Cost
        Control." ICML 2023.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.favmac import AdditiveSetFunction
        >>> from pyhealth.calib.predictionset.favmac.core import FavMac_GreedyRatio
        >>> K = 3
        >>> C_max = float(K)
        >>> cost_fn = AdditiveSetFunction(np.ones(K) / C_max, mode="cost")
        >>> util_fn = AdditiveSetFunction(np.ones(K), mode="util")
        >>> proxy_fn = AdditiveSetFunction(np.ones(K) / C_max, mode="proxy")
        >>> fm = FavMac_GreedyRatio(
        ...     cost_fn, util_fn, proxy_fn, target_cost=1.0 / C_max, C_max=1.0)
        >>> rng = np.random.default_rng(0)
        >>> for _ in range(30):
        ...     logit = rng.normal(size=K)
        ...     y = (rng.uniform(size=K) < 0.4).astype(int)
        ...     _ = fm.update(logit, y)
        >>> predset, _ = fm(np.array([1.0, -0.5, 0.2]), update=False)
        >>> predset
        array([1, 0, 0])
    """

    def __init__(self, cost_fn, util_fn, proxy_fn, target_cost, delta=None, C_max=1.) -> None:
        self.target_cost = target_cost
        self.delta = delta

        self.cost_fn = cost_fn # (S, Y)
        self.util_fn = util_fn # (S, Y=None, pred=None)
        self.proxy_fn = proxy_fn # (S, pred)

        #Threshold
        self.t = None

        # reserved parameters to avoid repeating queries
        self._thresholds_mem = {}
        self._cnt = 0

        self.quantiletree = quantiletree.QuantileTree()
        self._queue = deque()
        self.C_max = C_max

    def _add_sample(self, predset, extra_info):
        costs, proxies = extra_info
        _sidx = np.argsort(proxies)
        costs = np.asarray(costs)[_sidx]
        proxies = np.asarray(proxies)[_sidx]
        assert max(costs) <= 1 + _COST_TOLERANCE
        if self.delta is not None:
            costs = pd.Series(costs).cummax().values
            _valid_ts = [score for cost, score in zip(costs, proxies) if cost > self.target_cost + _COST_TOLERANCE] # more like invalid ts
            t_k_i = min(_valid_ts) if len(_valid_ts) > 0 else np.inf
            self.quantiletree.insert(t_k_i, 1)
            self._queue.append(t_k_i)
        else:
            curr_cost = 0
            for cost, score in zip(costs, proxies):
                if cost > curr_cost:
                    self.quantiletree.insert(score, cost - curr_cost)
                    curr_cost = cost
            self._queue.append((costs, proxies))

    def _query_threshold(self):
        n = len(self._queue)
        if self.delta is None:
            # Matches the paper's Eq. 18 (expected cost control):
            #   T_c = sup{t : (C_max + sum_i C+(t, Z_i)) / (n+1) <= target_cost}
            # which rearranges to sum_i C+(t, Z_i) <= target_cost*(n+1) - C_max,
            # i.e. exactly this cutoff. _add_sample() decomposes each
            # example's (proxy, cost) step function into weight increments
            # at each proxy score, so the tree's cumulative weight at a
            # given threshold t equals sum_i C+(t, Z_i) directly.
            cutoff = self.target_cost * (n+1) - self.C_max
            return self.quantiletree.query_cumu_weight(cutoff, prev=False)
        else:
            # The "-1" reserves one unit of probability mass for the
            # unseen (N+1)-th test point, the same finite-sample
            # correction used throughout split conformal prediction (see
            # e.g. base_conformal._query_quantile's ceil((1-alpha)(N+1))).
            # This matches the paper's own Appendix B.3, Algorithm 5
            # (COMPUTE THRESHOLD: q = ((N+1)*delta - 1) / tree.root.sum),
            # which follows directly from the Tc,delta derivation in the
            # proof of Theorem 4.6 (Appendix A.4).
            cutoff = self.delta * (n+1) - 1
            return self.quantiletree.query_cumu_weight(cutoff, prev=False)

    def _greedy_sequence(self, pred:np.ndarray):
        raise NotImplementedError()

    def _forward(self, logit, label=None):
        # return predset, (costs, cost_proxies)
        # costs[j] or cost_proxies[j] is for S_j
        # (S_0 \subset S_1 \ldots S_K)
        pred = expit(logit)
        Ss, proxies = self._greedy_sequence(pred)
        costs, predset = None, None
        if label is not None:
            costs = [self.cost_fn(S, label) for S in Ss]
        if self.t is not None:
            candidates = [S for S,v in zip(Ss, proxies) if v < self.t]
            predset = Ss[0] if len(candidates) == 0 else candidates[-1]
        return predset, (costs, proxies)


    def query_threshold(self, target_cost=None):
        if target_cost is not None:
            old_target_cost = self.target_cost
            self.target_cost = target_cost
            t = self._query_threshold()
            self.target_cost = old_target_cost
            return t
        if self._cnt not in self._thresholds_mem:
            self._thresholds_mem[self._cnt] = self._query_threshold()
        return self._thresholds_mem[self._cnt]

    def update(self, logit, label):
        predset, extra_info = self._forward(logit, label)
        self._add_sample(predset, extra_info)
        self._cnt += 1
        self.t = self.query_threshold()
        return predset, extra_info

    def init_calibrate(self, logits, labels):
        n = len(logits)
        for i, (_logit, _y) in tqdm.tqdm(enumerate(zip(logits, labels)), desc='initial calibration...', total=n):
            predset, extra_info = self._forward(_logit, _y)
            self._add_sample(predset, extra_info)
            self._cnt += 1
        self.t = self.query_threshold()

    def __call__(self, logit, label=None, update=True):
        if update and label is not None:
            return self.update(logit, label)
        return self._forward(logit, label)

class FavMac_GreedyRatio(FavMac):
    """FavMac that grows prediction sets greedily by value per unit of proxy cost.

    Each step adds the label with the largest ratio of value gained to proxy
    cost added. With an additive proxy the whole sequence comes from one sort;
    otherwise, or if that fails, it falls back to an O(K^2) search.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.favmac import AdditiveSetFunction
        >>> w = np.full(3, 1 / 3)
        >>> fm = FavMac_GreedyRatio(
        ...     cost_fn=AdditiveSetFunction(w, mode="cost"),
        ...     util_fn=AdditiveSetFunction(np.ones(3), mode="util"),
        ...     proxy_fn=AdditiveSetFunction(w, mode="proxy"),
        ...     target_cost=0.1,
        ... )
        >>> sets, _ = fm._greedy_sequence(np.array([0.9, 0.2, 0.6]))
        >>> [s.tolist() for s in sets]
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 1, 1]]
    """

    def _greedy_sequence(self, pred:np.ndarray):
        proxy_fn = lambda _S: self.proxy_fn(_S, pred=pred, target_cost = None if self.delta is None else self.target_cost)
        try:
            if self.proxy_fn.is_additive():
                Ss, _ = self.util_fn.greedy_maximize_seq(pred=pred, d_proxy = self.proxy_fn.values * (1-pred))
                return Ss, list(map(proxy_fn, Ss))
        except Exception:
            if not getattr(self, "_fallback_warned", False):
                logger.warning(
                    "greedy_maximize_seq failed; falling back to the O(K^2) path. "
                    "If the predictions contain NaN, the fallback will not recover either.",
                    exc_info=True,
                )
                self._fallback_warned = True

        Ss = [np.zeros(len(pred), dtype=int)]
        proxies = [proxy_fn(Ss[0])]
        while Ss[-1].min() == 0:
            S = Ss[-1].copy()
            curr_d_proxies = [np.nan] * len(S)
            for k in range(len(S)):
                if S[k] == 1: continue
                S[k] = 1
                curr_d_proxies[k] = proxy_fn(S) - proxies[-1]
                S[k] = 0
            k, du_div_dp = self.util_fn.greedy_maximize(S, pred=pred, d_proxy = np.asarray(curr_d_proxies))
            if k is None: break
            S[k] = 1
            Ss.append(S)
            proxies.append(curr_d_proxies[k] + proxies[-1])
        return Ss, proxies