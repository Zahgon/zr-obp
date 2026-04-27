from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
from sklearn.utils import check_random_state

from obp.dataset.synthetic import sample_random_uniform_coefficients


@dataclass
class CoefficientDrifter:
    """Class for synthesizing bandit data.

    Note
    -----
    By calling the `obtain_batch_bandit_feedback` method several times,
    we can resample logged bandit data from the same data generating distribution.
    This can be used to estimate confidence intervals of the performances of OPE estimators.

    If None is given as `behavior_policy_function`, the behavior policy will be generated from the true expected reward function. See the description of the `beta` argument, which controls the behavior policy.

    Parameters
    -----------
    drift_interval: int
        Controls interval of steps at which the coefficients are updated.

    transition_period: int, default=0
        Controls the period in which the coefficients are transitioning between new and old. The transition period
        always happened before the drift interval. Meaning, that if the drift interval is 5000 and the transition period
        500, the transition will be between step 4500 and step 5000.

    transition_type: str, default="linear"
        The type of transition (linear or weighted_sampled) to be applied while transitioning between two sets of
        coefficients.

    seasonal: bool, default=False
        When True, the coefficients will shift between two sets of coefficients representing a seasonal shift.

    base_coefficient_weight: float, default=0.0
        A floating point between 0.0 and 1.0 that represents a base coefficient weight that is consistent regardless of
        any drift. This can be used to ensure the severity of the drift over time.

    effective_dim_action_context: (optional) int, default=None
        Specifies the dimensions of the action context coefficients.

    effective_dim_context: (optional) int, default=None
        Specifies the dimensions of the context coefficients.

    random_state: int, default=12345
        Controls the random seed

    References
    ------------
    Emanuele Cavenaghi, Gabriele Sottocornola, Fabio Stella, and Markus Zanker.
    "Non stationary multi-armed bandit: Empirical evaluation of a new concept drift-aware algorithm.", 2021.

    """

    drift_interval: int
    transition_period: int = 0
    transition_type: str = "linear"  # linear or weighted_sampled
    seasonal: bool = False
    base_coefficient_weight: float = 0.0
    effective_dim_action_context: Optional[int] = None
    effective_dim_context: Optional[int] = None
    random_state: int = 12345

    played_rounds: int = 0
    context_coefs: Optional[deque] = None
    action_coefs: Optional[deque] = None
    context_action_coefs: Optional[deque] = None
    base_context_coef: Optional[np.ndarray] = None
    base_action_coef: Optional[np.ndarray] = None
    base_context_action_coef: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.random_state is None:
            raise ValueError("`random_state` must be given")
        self.random_ = check_random_state(self.random_state)
        self.available_rounds = self.drift_interval
        self.context_coefs = deque(maxlen=2)
        self.action_coefs = deque(maxlen=2)
        self.context_action_coefs = deque(maxlen=2)
        if self.effective_dim_action_context and self.effective_dim_context:
            self.update_coef()

    def update_coef(self) -> None:
        pass

    def get_coefficients(
        self,
        n_rounds: int,
        effective_dim_context: int = None,
        effective_dim_action_context: int = None,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pass

    def append_current_coefs(
        self,
        context_coefs: List[np.ndarray],
        action_coefs: List[np.ndarray],
        context_action_coefs: List[np.ndarray],
        rounds: int,
    ) -> None:
        pass

    def compute_weighted_coefs(self, coefs, base_coef, rounds, weights):
        pass
