"""
Parametric Symbolic Regression
"""

from multiprocessing import Pool, cpu_count
from typing import (
    Any,
    Callable,
    Final,
    Generic,
    Iterable,
    Literal,
    NoReturn,
    Self,
    TypeAlias,
    TypeVar,
    cast,
    final,
)

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from .base.func_unit import Constant, DelayedConstant, FuncUnit, Operation, Variable
from .expression import Expression, ExpressionBuilder, ExpressionTracker
from .metrics import Scorer, get_scorer
from .typing import (
    ArrayLike,
    BatchScoringOptions,
    Number,
    RngGeneratorSeed,
    ScoringOptions,
)
from .utils import always, compute_n_cpus


class _Missing:
    """
    Marker class for missing values.
    """

    @final
    def __bool__(self) -> bool:
        return False


ArrayLikeT = TypeVar("ArrayLikeT", ArrayLike, NDArray[Any])
EvolutionOptions: TypeAlias = Literal["crossover", "mutation", "reproduction"]
evo_options = ("crossover", "mutation", "reproduction")
_missing: Final[_Missing] = _Missing()


class ParametricSR(RegressorMixin, BaseEstimator, Generic[ArrayLikeT]):
    """
    Parametric Symbolic Regression
    """

    def __init__(
        self,
        expression_builder: ExpressionBuilder[ArrayLikeT] | None = None,
        n_gen: int = 10,
        n_per_gen: int = 200,
        n_elite: int = 10,
        n_survivor: int = 20,
        propagate_seeds: bool = True,
        scoring: ScoringOptions | Scorer = "rmse",
        batch_scoring: BatchScoringOptions = "median",
        filter_func: Callable[[Expression[ArrayLikeT]], bool] | None = None,
        penalty_func: Callable[[Expression[ArrayLikeT]], float] | float | None = None,
        warm_start: bool = False,
        n_jobs: int | None = 1,
        random_state: RngGeneratorSeed = None,
        track_evolution: bool = False,
        verbose: int = 0,
    ) -> None:

        params: dict[str, Any] = {}
        self.expression_builder = expression_builder
        if expression_builder is None:
            params["expression_builder"] = None
        self._expression_builder: ExpressionBuilder[ArrayLikeT]

        if n_gen < 0 or n_per_gen < 0 or n_elite < 0:
            raise ValueError("All parameters must be non-negative.")
        if n_elite > n_per_gen:
            raise ValueError(
                "Number of elite individuals cannot be greater than "
                "number of individuals per generation."
            )
        self.n_gen = n_gen
        self.n_per_gen = n_per_gen
        self.n_elite = n_elite
        self.n_survivor = n_survivor

        self.scoring = scoring
        params["scoring"] = scoring
        self._scoring: Scorer
        self.batch_scoring = batch_scoring
        params["batch_scoring"] = batch_scoring

        self._seeds: list[ExpressionTracker[ArrayLikeT]] = []
        self.propagate_seeds = propagate_seeds

        self.filter_func = filter_func
        if filter_func is None:
            params["filter_func"] = filter_func
        self._filter_func: Callable[[Expression[ArrayLikeT]], bool]

        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.random_state = random_state

        self.track_evolution = track_evolution
        self.verbose = verbose

        self.set_params(**params)

        # fitting-related properties
        self._current_gen: int = 0
        self._trackers: dict[int, list[ExpressionTracker[ArrayLikeT]]] = {
            0: self._seeds
        }
        self._estimators: list[Expression[ArrayLikeT]] = []
        self._raw_scores: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._parsimony_scores: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._seeds_raw_scores: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._seeds_parsimony_scores: NDArray[np.float64] = np.array(
            [], dtype=np.float64
        )

        # after successful fitting
        self.best_estimator_idx_: int
        self.best_estimator_: Expression[ArrayLikeT]
        self.estimators_: list[Expression[ArrayLikeT]]
        self.trackers_: dict[int, list[ExpressionTracker[ArrayLikeT]]]

    def set_params(self, **params: Any) -> Self:
        """
        Sklearn-style parameter setter. Changes made directly to the input parameters in `__init__`
        may not affect the internal state of the estimator; use the :func:`set_params` method
        to ensure proper updates.
        """
        super().set_params(**params)

        missing: _Missing = _missing

        # parameter setter hook for expression_builder
        builder: ExpressionBuilder[ArrayLikeT] | None | _Missing = params.pop(
            "expression_builder", missing
        )
        if not isinstance(builder, _Missing):
            if isinstance(builder, ExpressionBuilder):
                _builder = builder
            elif builder is None:
                from .collection import psr_collection

                _builder = cast(ExpressionBuilder[ArrayLikeT], psr_collection)
            else:
                raise TypeError("Expected ExpressionBuilder instance or None.")
            self._expression_builder = _builder

        if params.pop("n_gen", 1) < 1:
            raise ValueError("n_gen must be at least 1.")
        if params.pop("n_per_gen", 1) < 2:
            raise ValueError("n_per_gen must be at least 2.")
        if params.pop("n_elite", 1) < 0:
            raise ValueError("n_elite must be non-negative.")
        if params.pop("n_survivor", 20) < 2:
            raise ValueError("n_survivor must be at least 2.")
        if self.n_elite + self.n_survivor > self.n_per_gen:
            raise ValueError(
                "The total number of elite individuals and survivors cannot be "
                "greater than the number of individuals per generation."
            )

        scoring: ScoringOptions | Scorer | _Missing = params.pop("scoring", missing)
        if not isinstance(scoring, _Missing):
            if isinstance(scoring, Scorer):
                _scoring = scoring
            else:
                _scoring = get_scorer(scoring, missing)
            if not isinstance(_scoring, Scorer):
                raise ValueError(f"Invalid scoring: {scoring}")
            self._scoring = _scoring

        filter_func: Callable[[Expression[ArrayLikeT]], bool] | None | _Missing = (
            params.pop("filter_func", missing)
        )
        if filter_func is None:
            self._filter_func = always(True)
        elif not isinstance(filter_func, _Missing):
            self._filter_func = filter_func

        return self

    @property
    def current_gen(self) -> int:
        return self._current_gen

    @current_gen.setter
    def current_gen(self, value: int) -> NoReturn:
        raise AttributeError(
            "'current_gen' is a critical attribute and cannot be modified directly."
        )

    @property
    def is_fitted(self) -> bool:
        """
        Check if the model is fitted.

        Returns
        -------
        bool
            True if the model is fitted, False otherwise.
        """
        return hasattr(self, "best_estimator_") and self.best_estimator_.is_fitted

    @property
    def n_cpus(self) -> int:
        """
        Parse `n_jobs` and return the integer number of CPUs to use.
        """
        return compute_n_cpus(self.n_jobs)

    def add_seeds(
        self,
        seeds: tuple[
            list[str | Number | FuncUnit[ArrayLikeT]] | Expression[ArrayLikeT]
        ],
        *,
        types: Iterable[type["FuncUnit[ArrayLikeT]"]] = (
            Operation,
            Variable,
            Constant,
            DelayedConstant,
        ),
        custom_registry: dict[str | Number, FuncUnit[ArrayLikeT]] | None = None,
        init: bool = False,
    ) -> None:
        """
        Add seed expressions as guidance for the genetic algorithm.

        Parameters
        ----------
        seeds : tuple[list[str | Number | FuncUnit[ArrayLikeT]] | Expression[ArrayLikeT]]
            The seed expressions to add. For each seed, it should be either the DFS-ordered nodes to
            construct an :class:`Expression` tree, or an existing :class:`Expression` instance.

            See :func:`FuncUnit.import_list` for more details on the expected format of the `nodes`,
            `types`, `custom_registry`, and `init` parameters.
        types : Iterable[type["FuncUnit[ArrayLikeT]"]]
            The types of the nodes in the expression tree to consider when importing a node list.
        custom_registry : dict[str | Number, FuncUnit[ArrayLikeT]] | None
            A custom registry of function units to use during expression construction.
        init : bool
            Whether to initialize an unknown function unit.
        """
        for i, seed in enumerate(seeds, start=len(self._seeds)):
            tracker = self._expression_builder.seed(
                seed,
                types=types,
                custom_registry=custom_registry,
                init=init,
                return_tracker=True,
                tracker_props=dict(gen=0, idx=i),
            )
            self._seeds.append(tracker)

    def clear_seeds(self) -> None:
        """
        Clear the seed expressions.
        """
        self._seeds.clear()

    def _evolve(self) -> None:
        """
        Evolve the population for one generation.
        """
        n_cpus = self.n_cpus
        pass

    def fit(
        self,
        X: ArrayLikeT,
        y: ArrayLikeT,
        sample_weight: ArrayLikeT | None = None,
        batch_weight: ArrayLikeT | None = None,
        **fit_params: Any,
    ) -> Self:
        """
        Fit the model to the training data.

        Parameters
        ----------
        X : ArrayLikeT
            The input features.
        y : ArrayLikeT
            The target values.
        sample_weight : ArrayLikeT | None, optional
            Per data point sample weights for the training data.
        batch_weight : ArrayLikeT | None, optional
            Per batch weights for the training data.
        **fit_params : Any
            Additional fit parameters.

        Returns
        -------
        Self
            The fitted model.
        """
        if not self.warm_start:
            self.reset()

        self._expression_builder.psr_collection.variables

        return self

    def reset(self) -> None:
        """
        Reset the model to its initial state.
        """
        self._current_gen = 0
        self._trackers = {0: self._seeds}
        self._estimators = []
        self._raw_scores = np.array([], dtype=np.float64)
        self._parsimony_scores = np.array([], dtype=np.float64)
        self._seeds_raw_scores = np.array([], dtype=np.float64)
        self._seeds_parsimony_scores = np.array([], dtype=np.float64)

        for prop in (
            "best_estimator_idx_",
            "best_estimator_",
            "estimators_",
            "trackers_",
        ):
            if hasattr(self, prop):
                delattr(self, prop)

    def __sklearn_is_fitted__(self) -> bool:
        """
        Check if the model is fitted with sklearn's API.
        """
        return self.is_fitted
