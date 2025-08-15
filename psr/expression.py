"""
implementation for a mathematical expression
"""

from typing import (
    Any,
    Callable,
    Generator,
    Generic,
    Iterable,
    Literal,
    Self,
    Sequence,
    TypeAlias,
    TypeVar,
    overload,
)

from matplotlib.axes import Axes
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, OptimizeResult

from .base import Tree, FuncUnit, Operation, Variable, Constant, DelayedConstant
from .metrics import Scorer, get_scorer
from .typing import ArrayLike, Number, ScipyMinimizeOptions

ArrayLikeT = TypeVar("ArrayLikeT", ArrayLike, NDArray)

ScipyMinimizeFunction: TypeAlias = Callable[
    [*tuple[Number, ...], ArrayLikeT, ArrayLikeT, ArrayLikeT | None], float
]


class Expression(Tree[FuncUnit[ArrayLikeT]], Generic[ArrayLikeT]):
    """
    A class representing a mathematical expression as a tree structure.

    This class extends the Tree class (`~.base.tree.Tree`) to represent mathematical expressions,
    where each node is a function unit (FuncUnit) that can be an operation, variable, constant, etc.
    The expression can be evaluated, simplified, and manipulated like a mathematical expression.

    See `~.base.tree.Tree` for the base class implementation.
    """

    def __init__(
        self,
        value: FuncUnit[ArrayLikeT],
        /,
        idx: int = 0,
        parent: Self | None = None,
        children: Iterable[Self] | None = None,
    ) -> None:
        super().__init__(value, idx, parent, children)

    @property
    def func_unit(self) -> FuncUnit[ArrayLikeT]:
        """
        Alias for the node `value` attribute.

        Returns
        -------
        FuncUnit[ArrayLikeT]
            The function unit that represents this node.
        """
        return self.value

    @property
    def num_delayed_constants(self) -> int:
        """
        Returns the number of delayed constants in the subtree rooted at this node.

        **WARNING**: this number is not updated automatically. It is set manually and may not
        reflect the actual number of delayed constants, if the tree structure of the expression is
        modified without updating this value. Check `reindex_delayed_constants` method to update it.

        Returns
        -------
        int
            The **cached** number of delayed constants in the subtree rooted at this node.

        Notes
        -----
        To calculate the number of delayed constant in real time, you can use:
        >>> len([node for node in expression if node.func_unit.is_delayed])
        >>> len(expression.delayed_constants)
        """
        return self._num_dcs

    @num_delayed_constants.setter
    def num_delayed_constants(self, value: int) -> None:
        """
        ## Property Setter
        Set the number of delayed constants in the subtree rooted at this node as cached.

        Parameters
        ----------
        value : int
            The number of delayed constants to set.

        Raises
        ------
        ValueError
            If the number of delayed constants is negative.
        """
        if value < 0:
            raise ValueError("Number of delayed constants cannot be negative.")
        self._num_dcs = value

    def custom_validate(
        self, node: FuncUnit[ArrayLikeT], children: Iterable[FuncUnit[ArrayLikeT]]
    ) -> bool:
        """
        A custom validation method to check if the structure at **the current node** is valid.

        See Also
        --------
        validate : the main method for checking if the expression is valid
        """
        if self.func_unit.arity == len(self.children):
            return True
        return False

    def reindex_nodes(self, idx: int | None = 0, from_root: bool = True) -> int:
        """
        Reindexes the tree nodes in depth-first search (DFS) order, by default starting from the
        root node. See the implementation `~.base.tree.Tree.reindex` for more details.

        Parameters
        ----------
        idx : int | None
            The index to start reindexing from. If None, the initial index of the node is used.
        from_root : bool, default=True
            If True, the reindexing starts from the root node. If False, it starts from this node.
            In most cases, reindexing only makes sense when starting from the root node, as it
            ensures a consistent and correct indexing of all nodes in the tree.

        Returns
        -------
        int
            The total number of nodes in the subtree rooted at this node, or the root tree if
            `from_root` is True.

        See Also
        --------
        custom_validate, validate : expression validation methods, recommended to use before
            reindexing
        ~.base.tree.Tree.reindex : the base class implementation
        reindex_delayed_constants : the method for reindexing delayed constants in the expression
            tree
        refresh : the main method for refreshing and reindexing the expression tree
        """
        return super().reindex(idx, from_root=from_root)

    def reindex_delayed_constants(self, idx: int = 0, from_root: bool = True) -> int:
        """
        Reindexes the delayed constants in the expression tree.

        Parameters
        ----------
        idx : int, default=0
            The starting index for reindexing. This should always be 0 when `from_root` is True.
        from_root : bool, default=True
            If True, the reindexing starts from the root of the expression tree.

        Returns
        -------
        int
            The total number of delayed constants in the subtree rooted at this node, or the root
            tree if `from_root` is True.

        Raises
        ------
        TypeError
            If the function unit is delayed but not a DelayedConstant.

        See Also
        --------
        custom_validate, validate : expression validation methods, recommended to use before
            reindexing
        refresh : the main method for refreshing and reindexing the expression tree
        ~.base.func_unit.DelayedConstant : a class representing a delayed constant
        """
        target = self.root if from_root else self
        func_unit = target.func_unit

        if func_unit.is_delayed:
            if not isinstance(func_unit, DelayedConstant):
                raise TypeError(
                    f"Expected DelayedConstant but got {type(func_unit).__name__}"
                )
            func_unit.index = idx
            idx += 1

        n = 0
        for child in target.children:
            n += child.reindex_delayed_constants(idx + n, from_root=False)

        target.num_delayed_constants = n + int(target.func_unit.is_delayed)
        return target.num_delayed_constants

    def refresh(
        self,
        idx: int | None = 0,
        idx_dc: int = 0,
        validate: bool = True,
        check_structure: bool = True,
        from_root: bool = True,
    ) -> tuple[int, int]:
        """
        Reindexes the nodes and delayed constants in the expression tree.

        Parameters
        ----------
        idx : int | None, default=0
            The starting index for reindexing the nodes. If None, the node indices are not changed.
            This should always be 0 when `from_root` is True.
        idx_dc : int, default=0
            The starting index for reindexing the delayed constants. This should always be 0 when
            `from_root` is True.
        validate : bool, default=True
            If True, the expression is validated **before** reindexing.
        check_structure : bool, default=True
            If True, the structure of the expression is checked before reindexing. Only used when
            `validate` is True.
        from_root : bool, default=True
            If True, the reindexing starts from the root of the expression tree.

        Returns
        -------
        tuple[int, int]
            A tuple containing:
            - The total number of nodes in the subtree rooted at this node, or the root tree if
              `from_root` is True.
            - The total number of delayed constants in the subtree rooted at this node, or the root
              tree if `from_root` is True.

        Raises
        -------
        InvalidExpressionError
            If the expression is invalid.

        See Also
        --------
        custom_validate, validate : expression validation methods, recommended to use before
            reindexing
        reindex_nodes : reindexes only the nodes in the expression tree
        reindex_delayed_constants : reindexes only the delayed constants in the expression tree
        """
        if validate:
            self.validate(check_structure=check_structure, from_root=from_root)
        n_nodes = super().reindex(idx, from_root=from_root)
        n_dcs = self.reindex_delayed_constants(idx_dc, from_root=from_root)
        return n_nodes, n_dcs

    def detach(
        self,
        value_detacher: (
            Callable[[FuncUnit[ArrayLikeT]], FuncUnit[ArrayLikeT]] | None
        ) = None,
        as_root: bool = True,
    ) -> Self:
        """
        Detaches the expression rooted at the current node from its original tree (the whole
        expression tree) as a new copy. The purpose of this method is to create a new expression
        tree with the same structure and values, but without any references to the original tree.
        Cross-references between different trees can cause issues when manipulating the trees, so
        this method is useful to avoid such issues.

        Parameters
        ----------
        value_detacher : Callable[[FuncUnit[ArrayLikeT]], FuncUnit[ArrayLikeT]] | None, default=None
            A function that takes the value of the node (`self.value`) and returns a copy of it.
            In certain cases, `self.value` may be a mutable object that can cause cross-referencing
            issues. This custom detacher function can be used to create a new copy of the value.

            The node value of an expression node is a function unit. `FuncUnit` class and subclasses
            have a copy method that can be used to create a new copy of the value, which is used by
            default, if no custom detacher is provided.
        as_root : bool, default=True
            If True, the detached tree will be treated as a root tree and the parent will be set to
            None. This means that the new tree will not have any parent, and it will be a standalone
            tree. In other words, the returned expression will not be related to the
            expression tree.

            If False, the parent of the detached tree will be set to the original parent. In most
            cases, you should **NOT** use this option, as it can lead to cross-referencing issues.

        Returns
        -------
        Self
            A new instance of the expression tree with the same structure and values, but detached
            from the original expression tree. The detached tree will have no references to the
            original expression tree, unless `as_root` is False (not recommended).
        """
        if value_detacher is None:

            def default_value_detacher(x: FuncUnit[ArrayLikeT]) -> FuncUnit[ArrayLikeT]:
                return x.copy()

            value_detacher = default_value_detacher

        return super().detach(value_detacher=value_detacher, as_root=as_root)

    def forward(
        self,
        X: ArrayLikeT,
        C: ArrayLikeT | Sequence[Number | None] | None,
        **kwargs: Any,
    ) -> ArrayLikeT | Number:
        """
        Evaluates the expression tree.

        Parameters
        ----------
        X : ArrayLike (keyword-only)
            Input data array, typically a 2D array-like structure where each row represents a data
            point and each column represents a variable.
        C : ArrayLike | Sequence[Number | None] | None (keyword-only)
            Array of delayed constants, used to pass constants determined at fit time. Should be a
            1D array-like structure where each element represents a delayed constant. The length
            should match the number of delayed constants in the expression tree.

            If None or an element is None, the fitted value of the corresponding delayed constant
            will be used. If a None is provided to a not fitted delayed constant, it will result in
            an error during evaluation.

            Values provided in `C` take precedence over the fitted values.
        **kwargs : Any
            Additional keyword arguments to pass to the evaluation method.

        Returns
        -------
        ArrayLike | Number
            The result of evaluating the expression tree.

        See Also
        --------
        ~.base.func_unit.FuncUnit.evaluate : the evaluation method for function units
        """
        return self.func_unit.forward(
            *(child.forward(X=X, C=C, **kwargs) for child in self.children),
            X=X,
            C=C,
            **kwargs,
        )

    def format(
        self,
        protect: bool = False,
        C: ArrayLikeT | Sequence[Number | None] | None = None,
        C_use_fitted: bool = False,
        C_protection_rules: Sequence[None | bool] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Formats the expression tree into a string representation.

        Parameters
        ----------
        protect : bool, default=False
            If True, the returned string representation will be protected and can be directly used
            to compose new expressions without being altered.

            For example, `X1 + 1` can not be directly applied to a multiplication `2 * X1 + 1`. If
            using `protect=True`, the expression should be formatted as `(X1 + 1)`, instead. In this
            case, multiplication requires protection and addition also requires protection.

            Protection goes both ways. `X1 + 1` can be directly applied to `exp(X1 + 1)`. In this
            case, addition requires protection but exponentiation does not.
        C : ArrayLikeT | Sequence[Number | None] | None, default=None
            Array of delayed constants to use in the formatting. This can be used when the delayed
            constants are known and you need to get the string representation of the expression tree
            using the values to represent the delayed constants.

            If `C` is provided, the delayed constant will be formatted using the value at its
            index in `C`, unless `C_use_fitted` is set to True and the fitted value is available.

            For example, for an expression `C1 * X1 + 1 + C2`, you can provide `C = [5.0, None]` to
            format the expression as `5.0 * X1 + 1 + C2`.
        C_use_fitted : bool, default=False
            Whether to use the fitted value from the delayed constant, if available, instead of
            the value from the previous input argument `C`.
        C_protection_rules : Sequence[None | bool] | None, default=None
            Array of protection rules for the delayed constants, corresponding to the elements in
            `C`. This is used to determine whether each delayed constant needs to be protected with
            parentheses when formatting the expression. Examples of constants needing protection
            include `1 + e`, etc. By default, no protection is assumed unless explicitly specified
            as True.

        Returns
        -------
        str
            A string representation of the expression tree, formatted according to the function
            units and their operations.

        See Also
        --------
        ~.base.func_unit.FuncUnit.format : the format method for function units
        """
        child_protections = self.func_unit.protection_rules
        child_formats = (
            child.format(
                protect=p_rule,
                C=C,
                C_use_fitted=C_use_fitted,
                C_protection_rules=C_protection_rules,
                **kwargs,
            )
            for child, p_rule in zip(self.children, child_protections)
        )
        return self.func_unit.format(
            *child_formats,
            protect=protect,
            C=C,
            C_use_fitted=C_use_fitted,
            C_protection_rules=C_protection_rules,
            **kwargs,
        )

    @property
    def delayed_constants(self) -> list[DelayedConstant]:
        """
        Returns a list of all delayed constants in the expression.
        """
        return [
            node.func_unit
            for node in self
            if isinstance(node.func_unit, DelayedConstant)
        ]

    @property
    def born_fitted(self) -> bool:
        """
        If the expression does not contain any delayed constants, it is considered "born fitted". In
        other words, no fitting is needed for the expression to be evaluated.

        Returns
        -------
        bool
            True if the expression does not require fitting, False otherwise.
        """
        return not any(node.func_unit.is_delayed for node in self)

    @property
    def is_fitted(self) -> bool:
        """
        Checks if the model is fitted. A fitted expression should have all its delayed constants
        fitted to the data. If there is no delayed constant, the expression is considered fitted.

        Returns
        -------
        bool
            True if the model is fitted, False otherwise.
        """
        return all(node.func_unit.is_fitted for node in self.iter(DelayedConstant))

    def formulate(
        self,
    ) -> Callable[[ArrayLikeT, *tuple[Number, ...]], ArrayLikeT | Number]:
        """
        Formulates the expression into a callable function that can be used to evaluate the
        expression.

        Returns
        -------
        Callable[[ArrayLikeT, *tuple[Number, ...]], ArrayLikeT | Number]
            A callable function that takes no arguments and returns the evaluated expression.

            The callable can be called as `evaluate(X, *args_dc_values)`, where `X` is the input
            data (a 2D array). This callable works with `scipy.optimize.curve_fit` for finding the
            optimal values for the delayed constants.
        """
        num_dc = len(tuple(self.iter(DelayedConstant)))
        args_dc = ", ".join([f"arg{i}" for i in range(num_dc)])
        args_dc_type = ", ".join([f"arg{i}: Number" for i in range(num_dc)])

        # tricking type hint
        local_scope: dict[
            str, Callable[[ArrayLikeT, *tuple[Number, ...]], ArrayLikeT | Number]
        ] = {}
        exec(
            f"def evaluate(X : ArrayLikeT, {args_dc_type}):\n"
            f"    return self.forward(X=X, C=({args_dc},))",
            {"ArrayLikeT": ArrayLikeT, "Number": Number, "self": self},
            local_scope,
        )

        evaluate = local_scope["evaluate"]
        return evaluate

    def formulate_minimize(
        self, scoring: Literal["mae", "mse", "rmse", "r2"] | str | Scorer = "rmse"
    ) -> ScipyMinimizeFunction:
        """
        Formulates the expression into a callable function for minimization. The callable will have
        the signature: `evaluate(*args_dc, X, y, sample_weight)` where `*args_dc` are the delayed
        constants, and `X`, `y`, and `sample_weight` are the input data, target values, and sample
        weights, respectively. The returned callable function works with `scipy.optimize.minimize`
        for finding the optimal values for the delayed constants.

        Parameters
        ----------
            The scoring method to use for evaluating the fit. Can be a string or a custom Scorer
            object. If a string is provided, it should be one of the supported methods:
                - "mae": Mean Absolute Error
                - "mse": Mean Squared Error
                - "rmse": Root Mean Squared Error
                - "r2": R2 Score
            The scoring method will be modified so that the greater the better is enforced.

        Returns
        -------
        Callable[[*tuple[Number, ...], ArrayLikeT, ArrayLikeT, ArrayLikeT | None], float]
            A callable function that takes the delayed constants/arguments, the input data `X`,
            target data `y`, and the sample weight `sample_weight`, and returns a float.
        """
        if isinstance(scoring, str):
            scorer = get_scorer(scoring)
            if scorer is None:
                raise ValueError(f"Unknown scoring method: {scoring}")
        else:
            scorer = scoring

        num_dc = len(tuple(self.iter(DelayedConstant)))
        args_dc = ", ".join([f"arg{i}" for i in range(num_dc)])
        args_dc_type = ", ".join([f"arg{i}: Number" for i in range(num_dc)])

        # tricking type hint
        local_scope: dict[str, ScipyMinimizeFunction] = {}
        exec(
            f"def evaluate(\n"
            f"    {args_dc_type},\n"
            f"    X: ArrayLikeT,\n"
            f"    y: ArrayLikeT,\n"
            f"    sample_weight: ArrayLikeT | None,\n"
            f"):\n"
            f"    y_pred = self.forward(X=X, C=({args_dc},))\n"
            f"    return -scorer(y, y_pred, sample_weight=sample_weight)",
            {
                "Number": Number,
                "ArrayLikeT": ArrayLikeT,
                "self": self,
                "scorer": scorer,
            },
            local_scope,
        )

        evaluate = local_scope["evaluate"]
        return evaluate

    @overload
    def fit(
        self,
        X: ArrayLikeT,
        y: ArrayLikeT,
        *,
        sample_weight: ArrayLikeT | None = None,
        func_minimize: ScipyMinimizeFunction | None = None,
        scoring: Literal["mae", "mse", "rmse", "r2"] | str | Scorer = "rmse",
        minimize_options: ScipyMinimizeOptions | None = None,
        return_result: Literal[True],
    ) -> tuple[Self, OptimizeResult | None]: ...
    @overload
    def fit(
        self,
        X: ArrayLikeT,
        y: ArrayLikeT,
        *,
        sample_weight: ArrayLikeT | None = None,
        func_minimize: ScipyMinimizeFunction | None = None,
        scoring: Literal["mae", "mse", "rmse", "r2"] | str | Scorer = "rmse",
        minimize_options: ScipyMinimizeOptions | None = None,
        return_result: Literal[False] = False,
    ) -> Self: ...

    def fit(
        self,
        X: ArrayLikeT,
        y: ArrayLikeT,
        *,
        sample_weight: ArrayLikeT | None = None,
        func_minimize: ScipyMinimizeFunction | None = None,
        scoring: Literal["mae", "mse", "rmse", "r2"] | str | Scorer = "rmse",
        minimize_options: ScipyMinimizeOptions | None = None,
        return_result: bool = False,
    ) -> Self | tuple[Self, OptimizeResult | None]:
        """
        Fits the model to the data.

        Parameters
        ----------
        X : ArrayLikeT, 2-dimensional
            The input data.
        y : ArrayLikeT, 1-dimensional
            The target values.
        sample_weight : ArrayLikeT | None, default=None (keyword-only)
            The weights for each sample in the fitting process. Should be 1-dimensional if provided.
        func_minimize : ScipyMinimizeFunction | None, default=None (keyword-only)
            The function to use for minimization. If None, the output from the `formulate_minimize`
            method will be used; if provided, the function should follow the method's output
            signature. This is implemented so that the `formulate_minimize` method does not need to
            be repeated run when fitting the multiple sets of data.

            `scoring` will be ignored if `func_minimize` is provided.
        scoring : Literal["mae", "mse", "rmse", "r2"] | str | Scorer, default="rmse" (keyword-only)
            The scoring method to use for evaluating the fit. Can be a string or a custom Scorer
            object. If a string is provided, it should be one of the supported methods:
                - "mae": Mean Absolute Error
                - "mse": Mean Squared Error
                - "rmse": Root Mean Squared Error
                - "r2": R2 Score
            The scoring method will be modified so that the greater the better is enforced.

            If `func_minimize` is provided, the `scoring` will be ignored.
        minimize_options : ScipyMinimizeOptions | None, default=None (keyword-only)
            Arguments to pass to the `scipy.optimize.minimize` function. Not all arguments are
            supported. Arguments such as `x0` and `bounds` are compiled automatically and cannot be
            passed here.
        return_result : bool, default=False (keyword-only)
            Whether to return the result of the optimization process along with the fitted model.
            If True, a tuple (Self, OptimizeResult | None) will be returned; if False, only the
            fitted model will be returned, which is compatible with sklearn API.

        Returns
        -------
        Self | tuple[Self, OptimizeResult | None]
            The fitted model or a tuple containing the fitted model and the optimization result.

        Raises
        ------
        ValueError
            If the input data is not valid.
        RuntimeError
            If the optimization process fails.

        See Also
        --------
        formulate, formulate_minimize : methods to formulate the expression as callable functions
            for optimization with `scipy.optimize`
        predict : method for predicting target values with the fitted values
        """
        if self.born_fitted:
            if return_result:
                return self, None
            return self

        if func_minimize is not None:
            func = func_minimize
        else:
            func = self.formulate_minimize(scoring=scoring)

        try:
            dcs = self.delayed_constants
            x0 = np.array([dc.initial_guess for dc in dcs])
            bounds = [dc.bounds for dc in dcs]
            result = minimize(
                func,
                x0=x0,
                args=(X, y, sample_weight),
                bounds=bounds,
                **(minimize_options or {}),
            )
            if not isinstance(result, OptimizeResult):
                raise RuntimeError("scipy.optimize.minimize failed")
            # if not result.success:  # failed optimization might still have valid values
            #     raise RuntimeError(result.message)
            if not np.all(np.isfinite(result.x)):
                raise RuntimeError("Optimization produced non-finite values")
            for dc, x in zip(dcs, result.x):
                dc.fitted_value = float(x)
        except Exception as e:
            result = None
            raise RuntimeError(f"Optimization failed: {e}")

        if return_result:
            return self, result
        return self

    def predict(self, X: ArrayLikeT, **kwargs: Any) -> ArrayLikeT | Number:
        """
        Predicts the target values for the given input data.

        Parameters
        ----------
        X : ArrayLikeT, 2-dimensional
            The input data.
        **kwargs : Any
            Additional keyword arguments to pass to the prediction process in the `forward` method.

        Returns
        -------
        ArrayLikeT | Number
            The predicted target values. This could be a 1-dimensional array or a single number.

        Raises
        ------
        ValueError
            If the model is not fitted yet.

        See Also
        --------
        forward, __call__ : the forward and call methods for evaluating the expression with custom
            values for the delayed constants
        fit : the fit method to fit the model to the data
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")
        return self.forward(X=X, C=None, **kwargs)

    def iter(
        self, *types: type[FuncUnit], from_root: bool = True
    ) -> Generator[Self, None, None]:
        """
        Iterate over the expression tree, yielding nodes of the specified types.

        Parameters
        ----------
        types : type[FuncUnit]
            The types of nodes to yield.

        from_root : bool, default=True
            Whether to start the iteration from the root of the expression tree.

        Yields
        ------
        Self
            The nodes of the specified types.

        See Also
        --------
        __iter__ : the default iterator over all nodes in the expression (sub)tree rooted at the
            current node
        """
        target = self.root if from_root else self
        for exp in target:
            if isinstance(exp.value, types):
                yield exp

    @overload
    def export_list(self, *, simple: Literal[False]) -> list[FuncUnit[ArrayLikeT]]: ...
    @overload
    def export_list(self, *, simple: Literal[True] = True) -> list[str | Number]: ...

    def export_list(
        self, *, simple: bool = True
    ) -> list[FuncUnit[ArrayLikeT]] | list[str | Number]:
        """
        Export the expression tree to a list of function units or their identities. This list will
        be in depth-first order (DFS).

        Parameters
        ----------
        simple : bool, default=True
            Whether to export only the identities of the function units (i.e., their names).

        Returns
        -------
        list[FuncUnit[ArrayLikeT]] | list[str | Number]
            The exported function units or their identities.
        """
        lst = self.to_list(plain=True)
        if simple:
            return [node.identity for node in lst]
        return lst

    @classmethod
    def import_list(
        cls,
        lst: (
            list[FuncUnit[ArrayLikeT] | str | Number]
            | list[FuncUnit[ArrayLikeT]]
            | list[str | Number]
        ),
        /,
        *,
        types: Iterable[type["FuncUnit"]] = (
            Operation,
            Variable,
            Constant,
            DelayedConstant,
        ),
        custom_registry: dict[str | Number, FuncUnit[ArrayLikeT]] | None = None,
        init: bool = False,
        _is_root: bool = True,
    ) -> Self:
        """
        Import the expression tree from a **list** of function units or their identities. The list
        should be in depth-first order (DFS).

        **Warning**: The provided list will be modified in place. Use a copy if you need to keep the
        original list intact.

        Parameters
        ----------
        lst : list[FuncUnit[ArrayLikeT] | str | Number] (*mix-and-match supported*)
            The list of function units or their identities. This parameter **must be a non-empty
            list**. In place changes will apply to the original list that is essential for the
            import process.
        types : Iterable[type["FuncUnit"]]
            The subclasses of `FuncUnit` to consider **in order** during identification. The first
            match is returned.
        custom_registry : dict[str | Number, FuncUnit[ArrayLikeT]] | None, default=None
            A custom registry for mapping identities to function units.
        init : bool, default=False
            Whether to initialize new function units if they are not found. The order of `types`
            also applies here - the first successful initialization will be used.

            > See `~.base.func_unit.FuncUnit.integrated_identify` for more details.
        _is_root : bool, default=True
            Whether this is a root call to build the expression tree, instead of a recursive call
            from within the method itself. This is used to determine whether to raise an error
            when the `lst` is empty or there are unused elements in the provided list after import.

            > This argument should in general not be used by the user directly.
        Returns
        -------
        Self
            A new expression tree

        Raises
        ------
        ValueError
            - If the provided list is empty.
            - If some element in the list cannot be identified as a function unit.
            - If there are unused elements in the list after import and `_is_root` is True.

        See Also
        --------
        export_list : method to export the expression tree to a list. An exported list should be
            importable with the `import_list` method.
        ~.base.func_unit.FuncUnit.integrated_identify : method to identify function units from their
            identities.
        """
        if not lst:
            raise ValueError("Empty list cannot be imported.")

        func_unit = lst.pop(0)
        if not isinstance(func_unit, FuncUnit):
            temp = FuncUnit.integrated_identify(
                func_unit, types=types, custom_registry=custom_registry, init=init
            )
            if temp is None:
                raise ValueError(
                    f"Cannot identify/initialize function unit for: {func_unit!r}"
                )
            func_unit = temp

        expression = cls(func_unit.copy())
        if (n_child := func_unit.arity) == 0:
            if _is_root and lst:
                raise ValueError(
                    f"Unused elements in the list. Import stopped at {func_unit!r}."
                )
            return expression

        for _ in range(n_child):
            if not lst:
                raise ValueError(
                    "Not enough elements in the list. "
                    f"{func_unit!r} needs {n_child} children."
                )
            child = cls.import_list(
                lst,
                types=types,
                custom_registry=custom_registry,
                init=init,
                _is_root=False,
            )
            expression.add_child(child)

        if _is_root and lst:
            raise ValueError(
                f"Unused elements in the list. Import stopped at {func_unit!r}."
            )

        expression.refresh()
        return expression

    def visualize(
        self,
        ax: Axes | None = None,
        with_index: bool = True,
        with_labels: bool = True,
        arrows: bool = True,
        **nxdraw_kwargs: Any,
    ) -> Axes:
        return super().visualize(
            ax=ax,
            with_index=with_index,
            with_labels=with_labels,
            arrows=arrows,
            **nxdraw_kwargs,
        )

    def __call__(
        self,
        X: ArrayLikeT,
        C: ArrayLikeT | Sequence[Number | None] | None,
        **kwargs: Any,
    ) -> ArrayLikeT | Number:
        """
        alias for the `forward` method

        See Also
        --------
        forward : the forward method to evaluate the expression
        ~.base.func_unit.FuncUnit.forward : the forward method for function units
        """
        return self.forward(X=X, C=C, **kwargs)


class ExpressionBuilder(Generic[ArrayLikeT]):
    """
    A builder class for constructing expression trees.

    Parameters
    ----------
    ArrayLikeT : TypeVar
        A type variable that is bound to array-like types.
    """

    pass
