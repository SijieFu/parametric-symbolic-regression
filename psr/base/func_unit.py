"""
This module contains the base class for function units in the PSR framework. A function unit
represents a node in a symbolic regression tree, encapsulating either an operation, a variable, a
constant, or a delayed constant.

For example, the function `y = x + 1` has three function units:
- `x` (variable)
- `1` (constant)
- `+` (operation)

The base `FuncUnit` class provides base functionality for all function units used in the PSR
framework.
"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from copy import deepcopy
import inspect
import pickle
from typing import (
    Any,
    Callable,
    final,
    Generic,
    Hashable,
    Iterable,
    NoReturn,
    Literal,
    Self,
    Sequence,
    Type,
    TypeVar,
)
import warnings

from numpy.typing import NDArray

from .formatter import Formatter
from ..typing import ArrayLike, Number

ArrayLikeT = TypeVar("ArrayLikeT", ArrayLike, NDArray)


class FuncUnit(Generic[ArrayLikeT], ABC):
    """
    Base class for function units in the PSR framework.

    A function unit can represent an operation, a variable, a constant, or a delayed constant.
    It is used to build symbolic regression trees and each function unit occupies one node in the
    tree.

    - `operation`: such as `+`, `-`, `*`, `/`, etc.
    - `variable`: such as `x0`, `x1`, etc.
    - `constant`: deterministic constant values such as `1.0`, `3.14`, etc.
    - `delayed constant`: a constant variable that is determined at fit time when fitting the
    function to data.

    The generic type for a `FuncUnit` should typically be one of `np.ndarray`, `torch.Tensor`, or
    similar types that can represent array-like data for your input data (X and y). A function unit
    should handle array-like data appropriately, including broadcasting and other tensor operations.

    Subclassing
    -----------
    The `immutable` parameter : bool, default=True. If set to `True`, instances of the subclass
    should not be modified after instantiation, especially for its core functionality. For example,
    an operation's core is the **operation** (e.g., addition); a variable's core is its column
    index in the input `X`; a constant's core is its value (e.g., `1.0`, `3.14`).

    The copy of an `immutable` instance should return itself to reduce memory usage. Otherwise, a
    new instance should be created with the same core attributes, but a different object identity.

    **Note**: There is no built-in function in `FuncUnit` to enforce immutability. You must use
    the `immutable` parameter to implement custom immutability logic. The `mutate` method offers
    a context manager to temporarily allow mutations.

    **When subclassing `FuncUnit`**
    - consider the `immutable` parameter and its implications for your subclass.
    - implement the `evaluate` method and follow the same signature as the base class.
    - implement the `reinit` method for getting a new **non-singleton** instance of the same
    function unit.
    """

    def __init_subclass__(cls, immutable: bool = True, **kwargs) -> None:
        """
        set up the subclass

        Parameters
        ----------
        immutable : bool, default=True
            Whether the class instances should be immutable.
        """
        cls._immutable = immutable
        cls.mutation_error = ValueError(
            f"{cls.__name__} is immutable and cannot be modified. "
            "Use context manager `with <instance>.mutate()` to temporarily allow modifications."
        )
        super().__init_subclass__(**kwargs)

    @property
    def name(self) -> str:
        """
        Get the name/representation of the function unit.

        Returns
        -------
        str
            The name or representation of the function unit. This is typically used for compling
            the string representation of the entire expression with the function unit.
        """
        return self._name

    @name.setter
    def name(self, new_name: str) -> None:
        """
        Set the name/representation of the function unit.

        Parameters
        ----------
        new_name : str
            The name or representation of the function unit. This must be a valid Python identifier.

        Raises
        ------
        ValueError
            If the new name is not a valid Python identifier.
        """
        if not new_name.isidentifier():
            raise ValueError(
                f"Invalid {self.__class__.__name__} function unit name: {new_name}. "
                f"Must be a valid Python identifier."
            )
        self._name = new_name

    @property
    def arity(self) -> int:
        """
        Get the arity of the function unit.

        Returns
        -------
        int
            The arity of the function unit, which is the number of arguments it takes. For example,
            an operation like `+` has an arity of 2, while a variable has an arity of 0.
        """
        return self._arity

    @arity.setter
    def arity(self, value: int) -> None:
        """
        Set the arity of the function unit.

        Parameters
        ----------
        value : int
            The arity of the function unit. This should be a non-negative integer.

        Raises
        ------
        ValueError
            - If the function unit is currently immutable.
            - If the new arity is not a non-negative integer.
        """
        if self.is_immutable and hasattr(self, "_arity"):
            raise self.mutation_error

        if not isinstance(value, int) or value < 0:
            raise ValueError(
                f"Invalid {self.__class__.__name__} function unit arity: {value}. "
                "Arity must be a non-negative integer."
            )
        self._arity = value

    @property
    def protection_rules(self) -> Sequence[bool]:
        """
        Get the protection rules for the function unit. This mostly applies to function units that
        are operators and takes arguments, e.g., operations such as `+`, `-`, `*`, `/`, etc. The
        protection rules apply to whether the string representation of the arguments needs to be
        protected with parentheses when formatting the expression.

        This property is specifically designed for the `Operation` subclass. The default
        implementation is for compatibility.

        Returns
        -------
        Sequence[bool]
            A sequence of boolean values representing the protection rules for the function unit.
            These rules are used to determine whether the operation needs to be protected with
            parentheses when formatting the expression.
        """
        if self.arity != 0:
            raise ValueError(
                f"Invalid {self.__class__.__name__} function has an arity of {self.arity}. "
                f"The default `protection_rules` must be customized to match the arity."
            )
        return tuple()

    @property
    def is_immutable(self) -> bool:
        """
        Check if the function unit is immutable.

        Returns
        -------
        bool
            True if the function unit is immutable, False otherwise.

        See Also
        --------
        mutate : context manager methods for mutating the function unit.
        """
        return self._immutable

    @property
    def is_singleton(self) -> bool:
        """
        Check if the function unit is a singleton.

        This property is specifically designed for the `SingletonFuncUnit` subclass. The default
        implementation is for compatibility, and the default behavior is to return False.

        Returns
        -------
        bool
            True if the function unit is a singleton, False otherwise (default: False).

        See Also
        --------
        copy : method to make a copy of the function unit. The copy of a singleton is itself.
        """
        return False

    @property
    def is_delayed(self) -> bool:
        """
        Check if the function unit is a delayed constant.

        This property is specifically designed for the `DelayedConstant` subclass. The default
        implementation is for compatibility.

        Returns
        -------
        bool
            True if the function unit is a delayed constant, False otherwise.
        """
        return False

    @property
    def is_fitted(self) -> bool:
        """
        Check if the function unit has been fitted to the data (or does not require fitting). False
        means that the function unit requires fitting **and** has not been fitted yet.

        This property is specifically designed for the `FittedFuncUnit` subclass. The default
        implementation is for compatibility. By default, regular function units do not require
        fitting, so this should return True.

        Returns
        -------
        bool
            True if the function unit has been fitted to the data, False otherwise.
        """
        return True

    @abstractmethod
    def evaluate(
        self,
        *args: ArrayLikeT | Number,
        X: ArrayLikeT | None = None,
        C: ArrayLikeT | Sequence[Number | None] | None = None,
        **kwargs: Any,
    ) -> ArrayLikeT | Number:
        """
        Evaluate the function unit with the given arguments.

        Parameters
        ----------
        *args : ArrayLikeT | Number
            Positional arguments to evaluate the function unit.
        X : ArrayLikeT | None, default=None
            Placeholder keyword argument for the input data array, typically a 2D array-like
            structure where each row represents a data point and each column represents a variable.
        C : ArrayLikeT | Sequence[Number | None] | None, default=None
            Placeholder keyword argument for the 1D array of delayed constants. This is used to pass
            constants that are determined at fit time when fitting the function to data.
        **kwargs : Any
            Keyword arguments to evaluate the function unit.

        Returns
        -------
        ArrayLikeT | Number
            The result of evaluating the function unit.

        See Also
        --------
        forward, __call__ : Alias methods for compatibility with PyTorch's `forward` method.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def format(self, *args: str, protect: bool = False, **kwargs: Any) -> str:
        """
        Method to format the function unit into a string representation for the entire expression.
        For operations that take multiple arguments, the `args` parameter will contain the
        string representations of the arguments to be formatted into the operation's template.

        Parameters
        ----------
        *args : str
            String representations of the arguments to be formatted into the operation's template.
            For non-operation function units, this should be empty/omitted.
        protect : bool, default=False
            Whether the returned string should be protected with parentheses, if necessary.

            For example, if the operation is `+` and the arguments are `x` and `y`, the returned
            string representation should be formatted as `x + y` with the template `{0} + {1}`. But
            if `x + y` is part of a larger expression, it should be protected with parentheses
            to ensure the correct order of operations, resulting in `({0} + {1})`.

            For already protected expressions, this parameter should not take effect. Examples of
            protected expressions are `x`, `max(x, y)`, `exp(x)`, etc. These expressions should not
            be protected again to avoid unnecessary parentheses.
        **kwargs : Any
            Additional keyword arguments to customize the formatting behavior.
        """
        raise NotImplementedError(
            "Subclasses must implement the format method to provide a string representation."
        )

    @final
    def forward(
        self,
        *args: ArrayLikeT | Number,
        X: ArrayLikeT | None = None,
        C: ArrayLikeT | Sequence[Number] | None = None,
        **kwargs: Any,
    ) -> ArrayLikeT | Number:
        """
        Alias for `evaluate` to evaluate the function unit, for compatibility with PyTorch's
        `forward` method.
        Evaluate the function unit with the given arguments.

        Parameters
        ----------
        *args : ArrayLikeT | Number
            Positional arguments to evaluate the function unit.
        X : ArrayLikeT | None, default=None
            Placeholder keyword argument for the input data array, typically a 2D array-like
            structure where each row represents a data point and each column represents a variable.
        C : ArrayLikeT | Sequence[Number] | None, default=None
            Placeholder keyword argument for the 1D array of delayed constants. This is used to pass
            constants that are determined at fit time when fitting the function to data.
        **kwargs : Any
            Keyword arguments to evaluate the function unit.

        Returns
        -------
        ArrayLikeT | Number
            The result of evaluating the function unit.

        See Also
        --------
        evaluate, __call__ : Alias methods for compatibility with PyTorch's `forward` method.
        """
        return self.evaluate(*args, X=X, C=C, **kwargs)

    @final
    def __call__(
        self,
        *args: ArrayLikeT | Number,
        X: ArrayLikeT | None = None,
        C: ArrayLikeT | Sequence[Number] | None = None,
        **kwargs: Any,
    ) -> ArrayLikeT | Number:
        """
        Alias for the `forward` method to evaluate the function unit, for compatibility with
        PyTorch's `__call__` method.
        Evaluate the function unit with the given arguments.

        Parameters
        ----------
        *args : ArrayLikeT | Number
            Positional arguments to evaluate the function unit.
        X : ArrayLikeT | None, default=None
            Placeholder keyword argument for the input data array, typically a 2D array-like
            structure where each row represents a data point and each column represents a variable.
        C : ArrayLikeT | Sequence[Number] | None, default=None
            Placeholder keyword argument for the 1D array of delayed constants. This is used to pass
            constants that are determined at fit time when fitting the function to data.
        **kwargs : Any
            Keyword arguments to evaluate the function unit.

        Returns
        -------
        ArrayLikeT | Number
            The result of evaluating the function unit.

        See Also
        --------
        evaluate, forward : Alias methods for compatibility with PyTorch's `forward` method.
        """
        return self.forward(*args, X=X, C=C, **kwargs)

    @contextmanager
    def mutate(self):
        """
        Context manager to allow temporary mutation of the instance.
        """
        self._immutable = False
        try:
            yield self
        finally:
            # restore to class level default
            del self._immutable

    def copy(self, deep: bool = False) -> Self:
        """
        Create a copy of the function unit. By default, the copy of an immutable function unit is
        itself - duplicated instances for an immutable function unit is redundant. For a mutable
        function unit, a copy is created to allow independent modification.

        Parameters
        ----------
        deep : bool, default=False
            Whether to create a deep copy of the function unit. For a shallow copy, some attributes
            may be shared between the original and the copy.

        Returns
        -------
        Self
            A copy of the function unit.

        See Also
        --------
        reinit : method to reinitialize the function unit, no matter if it immutable or not.
        """
        if self.is_immutable or self.is_singleton:
            return self
        return self.reinit(deep=deep)

    @abstractmethod
    def reinit(self, deep: bool = False) -> Self:
        """
        Reinitialize the function unit and get a new non-singleton instance (new object identity),
        regardless of immutability. The new instance should have the same core attributes.

        Parameters
        ----------
        deep : bool, default=False
            Whether to create a deep copy of the function unit. For a shallow copy, some attributes
            may be shared between the original and the copy.

        Returns
        -------
        Self
            A new **non-singleton** instance of the function unit with the same core attributes.
        """
        raise NotImplementedError

    def __copy__(self) -> Self:
        """
        Create a copy of the function unit.

        Returns
        -------
        Self
            A copy of the function unit.
        """
        return self.copy()

    def __deepcopy__(self) -> Self:
        """
        Create a deep copy of the function unit.

        Returns
        -------
        Self
            A deep copy of the function unit.
        """
        return self.copy(deep=True)

    def __bool__(self) -> Literal[True]:
        """
        Check if the function unit is truthy.

        Returns
        -------
        Literal[True]
            Always returns True for function units.
        """
        return True

    def __str__(self):
        """
        String representation of the function unit.
        """
        return self.name

    def __eq__(self, other: object) -> bool:
        """
        Check if two function units are equal. By default, they are considered equal if they
        - have the same class type
        - have the same name
        - have the same arity

        Parameters
        ----------
        other : object
            The other object to compare with.

        Returns
        -------
        bool
            True if the other object is a function unit and has the same name and arity, False
            otherwise.
        """
        if not isinstance(other, FuncUnit):
            return False
        if not type(self) is type(other):
            return False
        if self.name != other.name or self.arity != other.arity:
            return False
        return True


class SingletonFuncUnit(FuncUnit[ArrayLikeT], immutable=True):
    """
    A base class for singleton function units.

    This class is used to implement the singleton pattern for function units, ensuring that only
    one instance of a function unit with a given name exists. It provides a mechanism to create,
    retrieve, and delete instances of function units.

    Parameters
    ----------
    singleton : bool, default=True
        Whether to create a singleton instance of the function unit. When creating a singleton
        instance, it is stored in the class-level dictionary of instances. Otherwise, a new instance
        is created each time, which is not recommended in most cases.
    overwrite : bool, default=False
        Whether to overwrite an existing instance of the function unit with the same key/name.
        If set to True, the existing instance will be replaced with the new instance. If set to
        False, a new instance will be created, and the existing instance will be preserved.

        Only applies when `singleton` is set to True.

    Properties
    ----------
    _instances : dict[Hashable, Self]
        A class-level dictionary that stores all instances of the function unit, keyed by their
        names or custom hashable keys. Do not open this dictionary directly; use the provided
        methods to interact with function unit instances.
    key : Hashable
        The key/name of the function unit.
    immutable : bool
        Whether the function unit is immutable. By default, singleton function units are immutable
        after creation/initialization. This can be used to prevent accidental modification of the
        function unit after it has been created.
    """

    _instances: dict[Hashable, Self] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        subclassing hook to create a new instance dictionary for each subclass.
        """
        cls._instances: dict[Hashable, Self] = {}
        super().__init_subclass__(**kwargs)

    @abstractmethod
    def __new__(
        cls, *args: Any, singleton: bool = True, overwrite: bool = False, **kwargs: Any
    ) -> Self:
        """
        Create a new instance of the function unit. This method is overridden in subclasses to
        implement the singleton pattern.
        """
        return super().__new__(cls)

    @property
    def key(self) -> Hashable:
        """
        Get the key/name of the function unit. By default, the `name` property of the instance is
        used as its key. The `key` property is used when removing the instance from the class-level
        dictionary of instances. Subclasses should customize this property if the key is different
        from the `name` property.

        Returns
        -------
        Hashable
            The key/name of the function unit.

        See Also
        --------
        remove_instance, __del__ : Methods for deleting instances of the function unit.
        """
        return self.name

    @property
    def is_singleton(self) -> bool:
        """
        Check if the function unit is a singleton.

        Returns
        -------
        bool
            True if the function unit is a singleton, False otherwise (default: True).

        See Also
        --------
        copy : method to make a copy of the function unit. The copy of a singleton is itself.
        """
        if self.get_instance(self.key, None) is self:
            return True
        return False

    @classmethod
    def get_all_instances(cls) -> dict[Hashable, Self]:
        """
        Get all instances of the function unit.

        **Warning**: This method returns the original class-level dictionary of instances. You
        should not modify this dictionary directly, as it may lead to unexpected behavior.

        Returns
        -------
        dict[Hashable, Self]
            A dictionary containing all instances of the function unit, where the keys are the names
            of the function units and the values are the instances themselves.
        """
        return cls._instances

    @classmethod
    def get_instance(cls, key: Hashable, default: None | Self = None) -> Self | None:
        """
        Get an instance of the function unit by its key/name.

        Parameters
        ----------
        key : Hashable
            The key/name of the function unit.
        default : None | Self, optional
            The default value to return if the function unit does not exist. If None, it will return
            None if the function unit does not exist.

        Returns
        -------
        Self | None
            The instance of the function unit if it exists, otherwise None.

        Parameters
        ----------
        name : str
            The name of the function unit.

        Returns
        -------
        Self | None
            The instance of the function unit if it exists, otherwise None.
        """
        return cls._instances.get(key, default)

    @classmethod
    def has_instance(cls, key: Hashable, value: Self | None = None) -> bool:
        """
        Check if an instance of the function unit with the given key (and value) exists in the
        singleton registry. Non-singleton instances are not tracked.

        Parameters
        ----------
        key : Hashable
            The key/name of the function unit.
        value : Self | None, optional
            The value/instance of the function unit. The value is only checked when provided.

        Returns
        -------
        bool
            True if an instance with the given key (and value) exists in the singleton registry.
        """
        if value is None:
            return key in cls._instances
        return cls._instances.get(key, None) is value

    @classmethod
    def add_instance(
        cls, key: Hashable, instance: Self, *, overwrite: bool = False
    ) -> Self:
        """
        Add an instance of the function unit to the class-level instances dictionary.

        Parameters
        ----------
        key : Hashable
            The key/name of the function unit.
        instance : Self
            The instance of the function unit to be added.
        overwrite : bool, default=False (keyword-only)
            Whether to overwrite an existing instance with the same key/name. If False and an
            instance with the same key/name already exists, a ValueError will be raised.

        Returns
        -------
        Self
            The instance of the function unit that was added.

        Raises
        ------
        ValueError
            If an instance with the same key/name already exists and `overwrite` is False.
        """
        if not overwrite and key in cls._instances:
            raise ValueError(
                f"`{cls.__name__}` instance with key/name '{key}' already exists. "
                "Use `overwrite=True` to overwrite the existing instance."
            )
        cls._instances[key] = instance
        return instance

    @classmethod
    def remove_instance(
        cls, key: Hashable, error: Literal["raise", "ignore"] = "raise"
    ) -> None:
        """
        Remove an instance of the function unit from the class-level instances dictionary.

        Parameters
        ----------
        key : Hashable
            The key/name of the function unit to be removed.
        error : Literal["raise", "ignore"], default="raise"
            The error handling strategy when the function unit with the specified key/name does not
            exist. If "raise", a KeyError will be raised. If "ignore", no action will be taken.

        Raises
        ------
        KeyError
            If the function unit with the specified key/name does not exist and `error` is "raise".
        """
        if key in cls._instances:
            del cls._instances[key]
        elif error == "raise":
            raise KeyError(f"Function unit with key/name '{key}' does not exist.")

    @classmethod
    def rename_instance(cls, old_key: Hashable, new_key: Hashable, /) -> None:
        """
        Rename an existing instance of the function unit.

        Parameters
        ----------
        old_key : Hashable
            The current key/name of the function unit.
        new_key : Hashable
            The new key/name for the function unit.

        Raises
        ------
        KeyError
            If the function unit with the specified old_key/name does not exist.
        ValueError
            If an instance with the new_key/name already exists.
        """
        if old_key == new_key:
            return

        old_value = cls.get_instance(old_key, None)
        if old_value is None:
            raise KeyError(
                f"Function unit {cls.__name__} with key/name '{old_key}' does not exist."
            )

        new_value = cls.get_instance(new_key, None)
        if new_value is not None and new_value is not old_value:
            raise ValueError(
                f"A different function unit {cls.__name__} with key/name '{new_key}' already "
                "exists. Remove it first to proceed."
            )

        cls._instances[new_key] = cls._instances.pop(old_key)

    def __del__(self) -> None:
        """
        Destructor for the singleton function unit. This method is called when the instance is
        deleted. It removes the instance from the class-level instances dictionary.

        Raises
        ------
        KeyError
            If the instance's key is not found in the class-level instances dictionary, indicating
            that the instance was not added to the dictionary or has already been deleted.

        See Also
        --------
        key : the key for the function unit instance.
        """
        key = self.key
        if self.has_instance(key, self):
            del self._instances[key]
        else:
            raise KeyError(
                f"Cannot delete instance with the key '{key}' referenced in parameter list."
            )


class IndexedFuncUnit(ABC):
    """
    A base class for indexed function units. Should be used with either `FuncUnit` or
    `IndexedFuncUnit` when subclassing.

    An example of indexed function units is variables. The input data X is expected to be a 2D array
    and each column represents a variable. The column index is used to identify the variable, and
    thus variables are indexed.

    For indexed function units, their name/string representation is typically formatted as
    `{prefix}{index}`. Indexed function units of the same class type share one prefix, and the index
    in the string is typically 1-based. For example, `X1, X2, ...` can be used to represent the
    first variable, the second variable, and so on.

    Indexed function units of different class types must have different prefixes to avoid confusion.

    Subclassing
    -----------
    When subclassing `IndexedFuncUnit`, you must provide the prefix either:
    - Use `SubClass(IndexedFuncUnit, prefix="your_prefix")`. *higher priority*
    - Define a class-level attribute `_prefix` with the desired prefix value in the subclass body.

    If both methods are used, subclass argument takes precedence. The prefix must be a valid python
    identifier and may not conflict with existing prefixes.

    Properties
    ----------
    _prefix : `str`, the prefix for the indexed function unit. This is used in the class body for
        initialization.
    _prefix_dict : `dict[str, Type["IndexedFuncUnit"]]`, a dictionary mapping prefix names to their
        corresponding class types. This is used to ensure that indexed function units of different
        class types have different prefixes.
    prefix : `str`, the prefix for the indexed function unit.
    set_prefix : class method to set/update the prefix for the indexed function unit.
    """

    _prefix: str
    _prefix_dict: dict[str, Type["IndexedFuncUnit"]] = {}

    def __init_subclass__(cls, prefix: str | None = None, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        if not isinstance(prefix, str) and prefix is not None:
            raise ValueError("Invalid prefix argument. Must be a string.")

        _prefix = getattr(cls, "_prefix", None)
        if not isinstance(_prefix, str) and _prefix is not None:
            raise ValueError("Invalid _prefix class attribute. Must be a string.")

        prefix = prefix or _prefix
        if not prefix:
            raise ValueError(
                "Must provide either a prefix argument or a _prefix class attribute."
            )

        if not prefix.isidentifier():
            raise ValueError(
                f"Invalid prefix name: {prefix}. Must be a valid Python identifier."
            )

        if prefix in cls._prefix_dict:
            raise ValueError(
                f"Prefix name '{prefix}' has been claimed by another class."
            )

        cls._prefix = prefix
        cls._prefix_dict = IndexedFuncUnit._prefix_dict
        cls._prefix_dict[prefix] = cls

    @property
    def prefix(self) -> str:
        return self._prefix

    @classmethod
    def set_prefix(cls, prefix: str) -> None:
        """
        Set/update the prefix for the indexed function unit.

        Parameters
        ----------
        prefix : str
            The new prefix to set for the indexed function unit, which should
            1. Be a valid Python identifier.
            2. Not conflict with existing prefixes.

        Raises
        ------
        ValueError
            If the prefix is invalid or conflicts with existing prefixes.
        """
        prev_prefix = cls._prefix
        if prev_prefix == prefix:
            return

        if not prefix.isidentifier():
            raise ValueError(
                f"Invalid prefix name: {prefix}. Must be a valid Python identifier."
            )

        if cls._prefix_dict.setdefault(prefix, cls) is not cls:
            raise ValueError(
                f"Prefix name '{prefix}' has been claimed by another class."
            )

        cls._prefix_dict.pop(prev_prefix, None)
        cls._prefix = prefix


class Operation(SingletonFuncUnit[ArrayLikeT]):
    """
    Represents an operation in the symbolic regression tree.

    This class is used to encapsulate operations such as addition, subtraction, multiplication,
    division, etc. It can be subclassed to implement specific operations. An operation should take
    at least one argument and return a value of the same type as the input.

    Note that singleton mode is implemented for operations with the same name, so creating an
    operation with an existing name will return the existing instance unless `overwrite=True` is
    passed.

    Parameters
    ----------
    name : str
        The name of the operation. The name must be a valid Python identifier.
    arity : int
        The number of arguments the operation takes. This is used to validate the number of
        arguments passed to the operation during evaluation.
    operation : Callable[[*tuple[ArrayLikeT | Number, ...]], ArrayLikeT | Number]
        A callable that takes any number of arguments and returns a value of type T/int/float. For
        example, a callable that takes two arguments and returns their sum.

        - The callable must have `**kwargs` to allow for flexible argument passing.
        - The callable must be serializable using `pickle`, which means it cannot be a lambda
        function or a nested function. If you need to use a lambda function, you can serialize it
        using `dill` or `cloudpickle` to ensure it can be pickled and unpickled correctly.
    formatter : Formatter | tuple[str, Sequence[bool], bool]
        A template/formatter for the operation, used for formatting the mathematical expression that
        uses this operation.

        See the `Formatter` class in `~.base.formatter.Formatter` for more details. If a tuple is
        provided, it should contain:
        - `template: str`: The template string to use for formatting.
        - `protection_rules: Sequence[bool]`: The protection rules to apply to the formatted string.
        - `needs_protection: bool`: Whether the formatted string needs protection.
    singleton : bool, default=True (keyword-only)
        Whether to create a singleton instance of the operation. If True, the operation will be
        stored in the class-level dictionary of instances. If False, a new instance will be
        created each time, which is not recommended in most cases.
    overwrite : bool, default=False (keyword-only)
        Whether to overwrite an existing operation with the same name. If False and an operation
        with the same name already exists, the existing operation will be returned. Any provided
        parameters will be ignored.
        - Only applicable when `singleton` is set to True.
        - Only used in instantiation (`__new__`); ignored in `__init__`.

    Raises
    ------
    RuntimeError
        - If the instance could not be created.
    ValueError
        - If the name is not a valid Python identifier.
        - If the operation is not callable.
        - If the operation does not have at least `arity` arguments.
        - If the operation is not serializable using `pickle`.
    """

    def __new__(
        cls,
        name: str,
        arity: int,
        operation: Callable[[*tuple[ArrayLikeT | Number, ...]], ArrayLikeT | Number],
        formatter: Formatter | tuple[str, Iterable[bool], bool],
        *,
        singleton: bool = True,
        overwrite: bool = False,
    ) -> Self:
        """
        singleton mode implementation for operations with the same name

        Returns
        -------
        Self
            The created or existing operation instance.
        """
        if not singleton:
            return super().__new__(cls)

        if (instance := cls.get_instance(name)) and not overwrite:
            warnings.warn(
                f"Operation '{name}' already exists. Returning existing instance. "
                "The input parameters are ignored. Use `overwrite=True` for updating."
            )
            return instance

        instance = super().__new__(cls)
        if instance is None:
            raise RuntimeError(
                f"Failed to create a new instance of {cls.__name__} with name '{name}'."
            )
        cls.add_instance(name, instance, overwrite=overwrite)
        return instance

    def __init__(
        self,
        name: str,
        arity: int,
        operation: Callable[[*tuple[ArrayLikeT | Number, ...]], ArrayLikeT | Number],
        formatter: Formatter | tuple[str, Sequence[bool], bool],
        *,
        singleton: bool = True,
        overwrite: bool = False,
    ) -> None:
        """
        Initialize the operation with a callable that defines the operation's behavior. Note that
        singleton mode is implemented for operations with the same name, so creating an operation
        with an existing name will return the existing instance unless `overwrite=True` is passed.
        """
        if hasattr(self, "_name"):
            # the instance was initialized before
            return

        try:
            self.name = name
            self.arity = arity
            self.operation = operation

            if isinstance(formatter, tuple):
                formatter = Formatter(*formatter)
            self.formatter = formatter
        except Exception as e:
            self.__class__.remove_instance(name, error="ignore")
            raise e

    @property
    def name(self) -> str:
        """
        Get the name of the operation.

        Returns
        -------
        str
            The name of the operation, which is typically a valid Python identifier.
        """
        return self._name

    @name.setter
    def name(self, new_name: str) -> None:
        """
        Set the name of the operation. Typically, name should only be set during initialization.

        Parameters
        ----------
        new_name : str
            The name of the operation, which must be a valid Python identifier.

        Raises
        ------
        ValueError
            - If the instance is immutable.
            - If the value is not a valid Python identifier.
            - If there is a conflict with an existing instance.
        """
        if self.is_immutable and hasattr(self, "_name"):
            raise self.mutation_error

        if not new_name.isidentifier():
            raise ValueError(
                f"Invalid {self.__class__.__name__} name: {new_name}. "
                "Must be a valid Python identifier."
            )

        if not hasattr(self, "_name"):
            # still initializing the instance
            self._name = new_name
            return

        if not self.is_singleton:
            # the instance is not registered - keep unregistered
            self._name = new_name
            return

        self.__class__.rename_instance(self._name, new_name)
        self._name = new_name

    @property
    def operation(
        self,
    ) -> Callable[[*tuple[ArrayLikeT | Number, ...]], ArrayLikeT | Number]:
        """
        Get the operation callable.

        Returns
        -------
        Callable[[*tuple[ArrayLikeT | Number, ...]], ArrayLikeT | Number]
            The callable that defines the operation's behavior.
        """
        return self._operation

    @operation.setter
    def operation(
        self, value: Callable[[*tuple[ArrayLikeT | Number, ...]], ArrayLikeT | Number]
    ) -> None:
        """
        Set the operation callable.

        Parameters
        ----------
        value : Callable[[*tuple[ArrayLikeT | Number, ...]], ArrayLikeT | Number]
            The callable that defines the operation's behavior. This must be a serializable callable
            that can be pickled and unpickled.

        Raises
        ------
        ValueError
            - If the value is not callable.
            - If the value does not have at least `arity` arguments.
            - If the value does not have a valid Python identifier name.
            - If the value is not serializable using `pickle`.
        """
        if self.is_immutable and hasattr(self, "_operation"):
            raise self.mutation_error

        if not callable(value):
            raise ValueError(
                f"Invalid {self.__class__.__name__} operation: {value}. Must be a callable."
            )

        # Inspect the function's signature
        signature = inspect.signature(value)
        parameters = signature.parameters.values()
        has_varargs = any(
            param.kind == inspect.Parameter.VAR_POSITIONAL for param in parameters
        )

        if not hasattr(value, "__code__") or (
            value.__code__.co_argcount < self.arity and not has_varargs
        ):
            raise ValueError(
                f"Invalid {self.__class__.__name__} operation: {value}. "
                f"Must take at least {self.arity} arguments."
            )

        if not hasattr(value, "__name__") or not value.__name__.isidentifier():
            raise ValueError(
                f"Invalid {self.__class__.__name__} operation: {value}. "
                "Must be a valid Python identifier."
            )

        # check if the callable is serializable
        try:
            pickle.dumps(value)
        except pickle.PicklingError:
            raise ValueError(
                f"Invalid {self.__class__.__name__} operation: {value}. "
                "Must be a serializable callable."
            )

        self._operation = value

    @property
    def protection_rules(self) -> Sequence[bool]:
        """
        Get the protection rules for the operation's formatter. For example, if the formatter /
        template is `{0} + exp({1})`, the protection rules will be `[True, False]`, indicating
        that the first argument (the left-hand side of the `+` operation) needs to be protected
        with parentheses, while the second argument (the right-hand side of the `+` operation) does
        not.

        Returns
        -------
        Sequence[bool]
            A sequence of boolean values representing the protection rules for the operation.
            These rules are used to determine whether the operation needs to be protected with
            parentheses when formatting the expression.
        """
        return self.formatter.protection_rules

    def evaluate(
        self, *args: ArrayLikeT | Number, X: Any = None, C: Any = None, **kwargs: Any
    ) -> ArrayLikeT | Number:
        """
        Evaluate the operation with the given arguments.

        Parameters
        ----------
        *args : ArrayLikeT | Number
            Positional arguments to evaluate the operation.
        X : Any, default=None
            Placeholder keyword argument for the input data array, typically a 2D array-like
            structure where each row represents a data point and each column represents a variable.
            **NOT USED**
        C : Any, default=None
            Placeholder keyword argument for the array of delayed constants, typically a 1D
            array-like structure where each element represents a delayed constant. **NOT USED**
        **kwargs : Any
            Keyword arguments to evaluate the operation.

        Returns
        -------
        ArrayLikeT | Number
            The result of evaluating the operation.
        """
        return self.operation(*args, **kwargs)

    def format(self, *args: str, protect: bool = False, **kwargs: Any) -> str:
        """
        Format the operation into a string representation for the entire expression.

        Parameters
        ----------
        *args : str
            String representations of the arguments to be formatted into the operation's template.
            For example, if the operation is `+` and the arguments are `x` and `y`, the returned
            string representation should be formatted as `x + y` with the template `{0} + {1}`.
        protect : bool, default=False
            Whether the returned string should be protected with parentheses, if necessary.
        **kwargs : Any
            Additional keyword arguments to customize the formatting behavior. Not used here.

        Returns
        -------
        str
            The formatted string representation of the operation.
        """
        s = self.formatter.template.format(*args)
        if protect and self.formatter.needs_protection:
            return f"({s})"
        return s

    def reinit(self, deep: bool = False) -> Self:
        """
        Reinitialize the operation and get a new non-singleton instance (new object identity),
        regardless of immutability. The new instance should have the same core attributes.

        Parameters
        ----------
        deep : bool, default=False
            Whether to create a deep copy of the operation. For a shallow copy, some attributes may
            be shared between the original and the copy, e.g., the `operation` and `formatter`.

        Returns
        -------
        Self
            A new **non-singleton** instance of the operation with the same core attributes.
        """
        return self.__class__(
            name=self.name,
            arity=self.arity,
            operation=self.operation if not deep else deepcopy(self.operation),
            formatter=self.formatter if not deep else self.formatter.copy(),
            singleton=False,
        )

    def __repr__(self) -> str:
        """
        Return a string representation of the operation.

        Returns
        -------
        str
            A string representation of the operation.
        """
        return f"Operation(name={self.name}, arity={self.arity}, singleton={self.is_singleton})"

    def __eq__(self, other: object) -> bool:
        """
        Check if two operations are equal. Two operations are only equal if they have
        - (are of the same type)
        - the same arity
        - the same operation
        - the same formatter

        Parameters
        ----------
        other : object
            The other object to compare against.

        Returns
        -------
        bool
            True if the operations are equal, False otherwise.
        """
        if self is other:
            return True
        if (
            not isinstance(other, Operation)
            or self.arity != other.arity
            or self.operation != other.operation
            or self.formatter != other.formatter
        ):
            return False
        return True


class Variable(SingletonFuncUnit[ArrayLikeT], IndexedFuncUnit, prefix="X"):
    """
    Represents a variable in the symbolic regression tree.

    This class is used to encapsulate variables that can be used in mathematical expressions.
    Variables are typically used to represent input data or parameters in the symbolic regression
    process.

    In the implementation, the input data should be a 2D array-like structure where each row
    represents a data point and each column represents a variable. The variable's index in the
    array is used to reference the specific variable during evaluation.

    Note that singleton mode is used for variables with the same name, so creating a duplicate
    variable with the same variable index will return the existing instance.

    Parameters
    ----------
    index : int
        The index of the variable in the input data array.
    prefix : str | None
        The **prefix** name of variables. All variables share the same prefix. A variable will have
        a name formatted as "{prefix}{index+1}" where `{index}` is the variable's `index`, unless a
        specified `name` is provided.
        - If None, the default prefix will be used with no update (original default is `X`).
        - If string, the prefix must be a valid Python identifier, preferably just a single
        uppercase letter. This will change the default prefix for **all** variables, including those
        created in the past and future.
    name : str | None
        The name of the variable. If None, a default name using the prefix will be generated. The
        name must be a valid Python identifier, if provided.

        **Note**: For custom variable names, you need to make sure that different variables are
        not created with the same name. Otherwise, this could cause ambiguity in an expression.
    singleton : bool, default=True (keyword-only)
        Whether to enable singleton mode for the variable. If True, the variable will be stored
        in the class-level dictionary of instances. If False, a new instance will be created each
        time the variable is instantiated, which is not recommended in most cases.
    overwrite : bool, default=False (keyword-only)
        Whether to overwrite an existing variable with the same `index`. If False and a variable
        with the same `index` already exists, the existing variable will be returned. Any provided
        parameters will be ignored.

        Only used in instantiation (`__new__`); ignored in `__init__`.
    """

    @property
    def key(self) -> int:
        """
        Alias for `index`. The `key` is used to identify the variable instance in the class-level
        instances dictionary.
        """
        return self.index

    def __new__(
        cls,
        index: int,
        prefix: str | None = None,
        name: str | None = None,
        *,
        singleton: bool = True,
        overwrite: bool = False,
    ) -> Self:
        """
        singleton mode implementation for variables with the same index

        Returns
        -------
        Self
            The created or existing variable instance.
        """
        if not singleton:
            return super().__new__(cls)

        if (instance := cls.get_instance(index)) and not overwrite:
            warnings.warn(
                f"Variable with index '{index}' already exists. Returning existing instance. "
                "The input parameters are ignored. Use `overwrite=True` for updating."
            )
            return instance

        instance = super().__new__(cls)
        cls.add_instance(index, instance, overwrite=overwrite)
        return instance

    def __init__(
        self,
        index: int,
        prefix: str | None = None,
        name: str | None = None,
        *,
        singleton: bool = True,
        overwrite: bool = False,
    ) -> None:
        """
        Initialize the variable with its index.
        """
        if hasattr(self, "_name"):
            # the instance was initialized before
            return

        try:
            self.index = index
            if prefix is not None:
                self.set_prefix(prefix)
            self.name = name
        except Exception as e:
            self.__class__.remove_instance(self.key, error="ignore")
            raise e

    @property
    def index(self) -> int:
        """
        Get the index of the variable in the input data array.

        Returns
        -------
        int
            The index of the variable in the input data array.
        """
        return self._index

    @index.setter
    def index(self, value: int) -> None:
        """
        Set the index of the variable in the input data array.

        Parameters
        ----------
        value : int
            The index of the variable in the input data array. This must be a non-negative integer.

        Raises
        ------
        ValueError
            - If the variable is immutable.
            - If the value is not a non-negative integer.
        """
        if self.is_immutable and hasattr(self, "_index"):
            raise self.mutation_error

        if value < 0:
            raise ValueError(
                f"Invalid {self.__class__.__name__} variable index: {value}. "
                "Index must be a non-negative integer."
            )

        if not hasattr(self, "_index"):
            # still initializing the instance
            self._index = value
            return

        if not self.is_singleton:
            # the instance is not registered - keep unregistered
            self._index = value
            return

        self.__class__.rename_instance(self._index, value)
        self._index = value

    @property
    def name(self) -> str:
        """
        Get the name of the variable.

        Returns
        -------
        str
            The name of the variable, which is typically a valid Python identifier.
        """
        return self._name or f"{self.prefix}{self.index+1:d}"

    @name.setter
    def name(self, new_name: str | None) -> None:
        """
        Set the name of the variable.

        Parameters
        ----------
        new_name : str | None
            The new name of the variable. If None, the name will be set to the default (evaluated
            at runtime). If string, the name must be a valid Python identifier.

        Raises
        ------
        ValueError
            If the new name is not a valid Python identifier.
        """
        if new_name is None:
            self._name = new_name
            return

        if not new_name.isidentifier():
            raise ValueError(
                f"Invalid {self.__class__.__name__} function unit name: {new_name}. "
                f"Must be a valid Python identifier."
            )
        self._name = new_name

    @property
    def arity(self) -> int:
        """
        Get the arity of the variable, which is always 0.

        Returns
        -------
        int
            The arity of the variable, which is always 0 since a variable is not an operation and it
            does not process any arguments.
        """
        return 0

    @arity.setter
    def arity(self, value: int) -> NoReturn:
        """
        Not allowed: variables should always have an arity of 0.

        Raises
        ------
        ValueError
            Always raises a ValueError since the arity of a variable cannot be changed.
        """
        raise ValueError("Arity of a variable cannot be changed.")

    def evaluate(
        self, *args: Any, X: ArrayLikeT | None = None, C: Any = None, **kwargs: Any
    ) -> ArrayLikeT | Number:
        """
        Evaluate the variable with the given arguments.

        Parameters
        ----------
        *args : Any
            Positional arguments to evaluate the variable. **NOT USED**
        X : ArrayLikeT | None, default=None
            Keyword argument for the input data array, typically a 2D array-like structure where
            each row represents a data point and each column represents a variable.
        C : Any, default=None
            Placeholder keyword argument for the array of delayed constants, typically a 1D
            array-like structure where each element represents a delayed constant. **NOT USED**
        **kwargs : Any
            Keyword arguments to evaluate the variable.

        Returns
        -------
        ArrayLikeT | Number
            The result of evaluating the variable.
        """
        if X is None:
            raise ValueError("Input data array X must be provided.")
        return X[:, self.index]

    def format(self, *args: str, protect: bool = False, **kwargs: Any) -> str:
        """
        Format the variable into a string representation for the entire expression.

        Parameters
        ----------
        *args : str
            String representations of the arguments to be formatted into the variable's template.
            For variables, this should be empty/omitted.
        protect : bool, default=False
            Whether the returned string should be protected with parentheses, if necessary.

            A variable name is typically already protected, so this parameter should not
            take effect for variables.
        **kwargs : Any
            Additional keyword arguments to customize the formatting behavior. Not used here.

        Returns
        -------
        str
            The string representation of the variable. If the default format `X{index}` is used,
            the index will be 1-indexed in the string representation.
        """
        return self.name

    def reinit(self, deep: bool = False) -> Self:
        """
        Reinitialize the variable and get a new non-singleton instance (new object identity),
        regardless of immutability. The new instance should have the same core attributes.

        Parameters
        ----------
        deep : bool, default=False
            Whether to create a deep copy of the variable. This parameter is ignored since the new
            copy should always be a deep copy.

        Returns
        -------
        Self
            A new **non-singleton** instance of the variable with the same core attributes.
        """
        return self.__class__(index=self.index, name=self._name, singleton=False)

    def __repr__(self) -> str:
        """
        Return a string representation of the variable.

        Returns
        -------
        str
            A string representation of the variable.
        """
        return f"Variable(index={self.index}, name={self.name}, singleton={self.is_singleton})"

    def __eq__(self, other: object) -> bool:
        """
        Check if two variables are equal. Two variables are only equal if they are of the same type
        and have the same index.

        Parameters
        ----------
        other : object
            The other object to compare against.

        Returns
        -------
        bool
            True if the variables are equal, False otherwise.
        """
        if isinstance(other, Variable) and self.index == other.index:
            return True
        return False


class DelayedConstant(
    FuncUnit[ArrayLikeT], IndexedFuncUnit, prefix="C", immutable=False
):
    """
    Represents a delayed constant in the symbolic regression tree.

    A delayed constant is a constant value that is determined at fit time when fitting the function
    to data. It is used to represent constants that are not known until the fitting process occurs.

    In the implementation, to evaluate an expression containing a delayed constant, the input data
    must also include an array of delayed constants (e.g., guess values) subject to optimization.
    The value of the delayed constant is resolved with the provided values from the array and the
    index of the delayed constant in the array. The index of an delayed constant is dynamically
    updated prior to the evaluation of the expression, and the union of the indices of all delayed
    constants in an expression should be [0, 1, ..., n-1], where n is the number of delayed
    constants.

    Parameters
    ----------
    index : int | None, default=None
        The index of the delayed constant in the array of delayed constants. The index will be
        dynamically updated, thus the initial value is set to None.
    prefix : str | None, default=None
        The **prefix** name of delayed constants. All delayed constants share the same prefix. A
        delayed constant will have a name formatted as "{prefix}{index+1}" if `index` is set, or
        just "{prefix}" if `index` is not set.
        - If None, the default prefix will be used with no update (original default is `C`).
        - If string, the prefix must be a valid Python identifier, preferably just a single
        uppercase letter. This will change the default prefix for **all** delayed constants,
        including those created in the past and future.
    """

    def __init__(
        self,
        index: int | None = None,
        prefix: str | None = None,
        initial_guess: Number = 0.0,
        bounds: tuple[Number | None, Number | None] = (None, None),
    ) -> None:
        """
        Initialize the delayed constant with its name and index.
        """
        self.index = index
        if prefix is not None:
            self.set_prefix(prefix)
        self.initial_guess = initial_guess
        self.bounds = bounds

    @property
    def index(self) -> int | None:
        """
        Get the index of the delayed constant.

        Returns
        -------
        int | None
            The index of the delayed constant, or None if not set.
        """
        return self._index

    @index.setter
    def index(self, new_index: int | None) -> None:
        """
        Set the index of the delayed constant.

        Parameters
        ----------
        new_index : int | None
            The new index of the delayed constant, or None to unset it.

        Raises
        ------
        ValueError
            If the new index is not a non-negative integer or None.
        """
        if new_index is not None and new_index < 0:
            raise ValueError("Invalid index: must be a non-negative integer or None")

        self._index = new_index

    @property
    def name(self) -> str:
        """
        Get the name of the delayed constant.

        Returns
        -------
        str
            The name of the delayed constant.
        """
        if (index := self._index) is not None:
            return f"{self.prefix}{index+1:d}"

        return self.prefix

    @name.setter
    def name(self, new_name: str) -> NoReturn:
        """
        Illegal operation. The name of a delayed constant is automatically compiled with the prefix
        for the class (and the index). Only the prefix can be updated, which can be done with the
        prefix setter `self.prefix = <new_prefix>`.

        Raises
        ------
        ValueError
            If the name of the delayed constant is attempted to be set.

        See Also
        --------
        update_prefix : class method to update the default prefix for all delayed constants.
        """
        raise ValueError(
            f"The name of a delayed constant cannot be set. "
            f"Only the prefix can be updated."
        )

    @property
    def arity(self) -> int:
        """
        Get the arity of the delayed constant, which is always 0.

        Returns
        -------
        int
            The arity of the delayed constant, which is always 0 since a delayed constant is not an
            operation and it does not process any arguments.
        """
        return 0

    @arity.setter
    def arity(self, value: int) -> NoReturn:
        """
        Not allowed: delayed constants should always have an arity of 0.

        Raises
        ------
        ValueError
            Always raises a ValueError since the arity of a delayed constant cannot be changed.
        """
        raise ValueError("Arity of a delayed constant cannot be changed.")

    @property
    def is_delayed(self) -> bool:
        """
        Check if the function unit is a delayed constant.

        Returns
        -------
        bool
            True if the function unit is a delayed constant, False otherwise.
        """
        return True

    @property
    def is_fitted(self) -> bool:
        """
        Check if the function unit is fitted.

        Returns
        -------
        bool
            True if the function unit is fitted, False otherwise.
        """
        return self.fitted_value is not None

    @property
    def fitted_value(self) -> Number | None:
        """
        Get the fitted value of the delayed constant.

        Returns
        -------
        Number | None
            The fitted value of the delayed constant, or None if not set.
        """
        return getattr(self, "_fitted_value", None)

    @fitted_value.setter
    def fitted_value(self, value: Number | None) -> None:
        """
        Set the fitted value of the delayed constant.

        Parameters
        ----------
        value : Number | None
            The new fitted value to set for the delayed constant.
        """
        self._fitted_value = value

    def evaluate(
        self,
        *args: Any,
        X: Any = None,
        C: ArrayLikeT | Sequence[Number | None] | None = None,
        **kwargs: Any,
    ) -> ArrayLikeT | Number:
        """
        Evaluate the delayed constant with the given arguments.

        Parameters
        ----------
        *args : Any
            Positional arguments to evaluate the delayed constant. **NOT USED**
        X : Any, default=None
            Placeholder keyword argument for the input data array, typically a 2D array-like
            structure where each row represents a data point and each column represents a variable.
            **NOT USED**
        C : ArrayLikeT | Sequence[Number | None] | None, default=None
            Placeholder keyword argument for the array of delayed constants, typically a 1D
            array-like structure where each element represents a delayed constant.

            This parameter is optional if the delayed constant has been fitted. Otherwise, it must
            be provided.
        **kwargs : Any
            Keyword arguments to evaluate the delayed constant.

        Returns
        -------
        ArrayLikeT | Number
            The value of the delayed constant from the provided array of delayed constants.
        """
        if self.index is None:
            raise IndexError(
                "The index of the delayed constant is not set. "
                "Did you forget to run an automatic index assignment?"
            )

        if C is None:
            if (fitted_value := self.fitted_value) is None:
                raise ValueError(
                    "Array of delayed constants C must be provided if not fitted."
                )
            return fitted_value

        if (value := C[self.index]) is not None:
            return value

        if (fitted_value := self.fitted_value) is None:
            raise ValueError(
                "Array of delayed constants C must be provided if not fitted."
            )
        return fitted_value

    def format(
        self,
        *args: str,
        protect: bool = False,
        C: ArrayLikeT | Sequence[Number | None] | None = None,
        C_use_fitted: bool = False,
        C_protection_rules: Sequence[bool | None] | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Format the delayed constant into a string representation for the entire expression.

        Parameters
        ----------
        *args : str
            String representations of the arguments to be formatted into the delayed constant's
            template. For delayed constants, this should be empty/omitted.
        protect : bool, default=False
            Whether the returned string should be protected with parentheses, if necessary.

            A delayed constant is typically already protected, so this parameter should not take
            effect for delayed constants.
        C : ArrayLikeT | Sequence[Number | None] | None
            An optional sequence of known delayed constants to use when formatting delayed
            constants. Instead of using annotations such as `C1`, this can be used to provide
            the actual values.

            If `C` is provided, the delayed constant will be formatted using the value at its
            index in `C`, unless `C_use_fitted` is set to True and the fitted value is available.
        C_use_fitted : bool, default=False
            Whether to use the fitted value from the delayed constant, if available, instead of
            the value from the previous input argument `C`.
        C_protection_rules : Sequence[bool | None] | None
            An optional sequence of protection rules for the delayed constants, corresponding to the
            elements in `C`. If provided, this will be used to determine whether each delayed
            constant should be protected with parentheses, if necessary. Unless specified as True,
            the protection will not be applied.
        **kwargs : Any
            Additional keyword arguments to customize the formatting behavior. Not used here.

        Returns
        -------
        str
            The string representation of the delayed constant. The number in the string will be
            1-indexed.
        """
        index = self.index
        protect = bool(
            protect
            and C_protection_rules is not None
            and index is not None
            and len(C_protection_rules) > index
            and C_protection_rules[index]
        )

        s = self.name  # default
        if C_use_fitted and self.is_fitted:
            # use fitted value
            s = str(self.fitted_value).strip()
        elif C is not None:
            # use provided constants
            if index is None:
                raise ValueError(
                    "Found delayed constant without index. "
                    "Remove the input argument `C` or set the index."
                )
            if len(C) > index:
                s = str(C[index]).strip()

        if protect:
            return f"({s})"
        return s

    def reinit(self, deep: bool = False) -> Self:
        """
        Reinitialize the delayed constant and get a new non-singleton instance (new object identity)
        , regardless of immutability. The new instance should have the same core attributes.

        Parameters
        ----------
        deep : bool, default=False
            Whether to create a deep copy of the delayed constant. This parameter is ignored since
            the new copy should always be a deep copy.

        Returns
        -------
        Self
            A new **non-singleton** instance of the delayed constant with the same core attributes.
        """
        return self.__class__(
            index=self.index, initial_guess=self.initial_guess, bounds=self.bounds
        )

    def __repr__(self) -> str:
        """
        Return a string representation of the delayed constant.

        Returns
        -------
        str
            A string representation of the delayed constant.
        """
        return (
            f"DelayedConstant(index={self.index}, name={self.name}, initial_guess="
            f"{self.initial_guess}, bounds={self.bounds})"
        )

    def __str__(self) -> str:
        """
        Return a string representation of the delayed constant.

        Returns
        -------
        str
            A string representation of the delayed constant.
        """
        if self.is_fitted:
            return f"{self.name} ({self.fitted_value})"
        return self.name

    def __eq__(self, other: object) -> bool:
        """
        Check if two delayed constants are equal. Two delayed constants are only equal if they are
        of the same type. **The index value is ignored.**

        Parameters
        ----------
        other : object
            The other object to compare against.

        Returns
        -------
        bool
            True if the delayed constants are equal, False otherwise.
        """
        if isinstance(other, DelayedConstant):
            return True
        return False


class Constant(SingletonFuncUnit[ArrayLikeT]):
    """
    A class representing a constant value in a mathematical expression. A constant value is a fixed
    value (number) that does not change. Example: `3.14`, `2.718`, etc.

    Note that constant values are singletons, meaning that there is only one instance of a constant
    for each unique value. The value itself must be hashable and immutable to be used as keys
    in a dictionary.

    Parameters
    ----------
    value : Number
        The value of the constant. Must be hashable. Compatible types include `int` and `float`.
    name : str | None, default=None
        The string representation of the constant's name. If None, the name will be set to the
        string representation of the constant's `value`. The name is not required to be a valid
        Python identifier.
    needs_protection : bool, default=False
        Whether the constant value needs to be protected with parentheses when formatted. For
        example, if the `name` is a mathematical expression `1 + e`, it should be protected with
        parentheses to ensure correct evaluation order.
    singleton : bool, default=True (keyword-only)
        Whether to enable singleton mode for the constant. If True, the constant will be stored
        in the class-level dictionary of instances. If False, a new instance will be created each
        time the constant is instantiated, which is not recommended in most cases.
    overwrite : bool, default=False (keyword-only)
        Whether to overwrite an existing constant with the same value. If False and an operation
        with the same name already exists, the existing operation will be returned. Any provided
        parameters will be ignored.

        Only used in instantiation (`__new__`); ignored in `__init__`.
    """

    def __new__(
        cls,
        value: Number,
        name: str | None = None,
        needs_protection: bool = False,
        *,
        singleton: bool = True,
        overwrite: bool = False,
    ) -> Self:
        """
        singleton mode implementation for constants with the same **value**

        Returns
        -------
        Self
            The created or existing constant instance.
        """
        if not singleton:
            return super().__new__(cls)

        instance = cls.get_instance(value, None)
        if instance is not None and not overwrite:
            warnings.warn(
                f"Constant with value {value} already exists. Returning existing instance. "
                "The input parameters are ignored. Use `overwrite=True` for updating."
            )
            return instance

        instance = super().__new__(cls)
        cls._instances[value] = instance
        return instance

    def __init__(
        self,
        value: Number,
        name: str | None = None,
        needs_protection: bool = False,
        *,
        singleton: bool = True,
        overwrite: bool = False,
    ) -> None:
        """
        Initialize the constant with its value.
        """
        if hasattr(self, "_name"):
            # the instance was initialized before
            return

        try:
            self.value = value
            self.name = name
            self.needs_protection = needs_protection
        except Exception as e:
            self.__class__.remove_instance(value, error="ignore")
            raise e

    @property
    def name(self) -> str:
        """
        Get the name of the constant.

        Returns
        -------
        str
            The string representation of the constant's value.
        """
        return self._name or str(self.value)

    @name.setter
    def name(self, new_name: str | None) -> None:
        """
        Set the name of the constant.

        Parameters
        ----------
        new_name : str | None
            The string representation of the constant's name. If None, the name will be set to
            the string representation of the constant's value. The name is not required to be a
            valid Python identifier, and any leading/trailing whitespace will be stripped.
        """
        self._name = None if new_name is None else new_name.strip()

    @property
    def value(self) -> Number:
        """
        Get the value of the constant.

        Returns
        -------
        Number
            The value of the constant.
        """
        return self._value

    @value.setter
    def value(self, new_value: Number) -> None:
        """
        Set the value of the constant.

        Parameters
        ----------
        new_value : Number
            The value of the constant. This must be a valid Python literal or expression.

        Raises
        ------
        ValueError
            - If the instance is immutable.
            - If there is a conflict with an existing constant.
        """
        if self.is_immutable and hasattr(self, "_value"):
            raise self.mutation_error

        if not hasattr(self, "_value"):
            # still initializing the instance
            self._value = new_value
            return

        if self.is_singleton:
            # the instance is not registered - keep unregistered
            self._value = new_value
            return

        self.__class__.rename_instance(self._value, new_value)
        self._value = new_value

    @property
    def arity(self) -> int:
        """
        Get the arity of the constant, which is always 0.

        Returns
        -------
        int
            The arity of the constant, which is always 0 since a constant does not take any
            arguments.
        """
        return 0

    @arity.setter
    def arity(self, value: int) -> NoReturn:
        """
        Not allowed: constants should always have an arity of 0.

        Raises
        ------
        ValueError
            Always raises a ValueError since the arity of a constant cannot be changed.
        """
        raise ValueError("Arity of a constant cannot be changed.")

    def evaluate(
        self, *args: Any, X: Any = None, C: Any = None, **kwargs: Any
    ) -> Number:
        """
        Evaluate the constant with the given arguments.

        Parameters
        ----------
        *args : ArrayLikeT | Number
            Positional arguments to evaluate the constant. Ignored since a constant does not depend
            on any arguments. **NOT USED**
        X : Any, default=None
            Placeholder keyword argument for the input data array. **NOT USED**
        C : Any, default=None
            Placeholder keyword argument for the array of constants. **NOT USED**
        **kwargs : Any
            Keyword arguments to evaluate the constant. **NOT USED**

        Returns
        -------
        Number
            The value of the constant.
        """
        return self.value

    def format(self, *args: str, protect: bool = False, **kwargs: Any) -> str:
        """
        Format the constant into a string representation for the entire expression.

        Parameters
        ----------
        *args : str
            String representations of the arguments to be formatted into the constant's template.
            For constants, this should be empty/omitted.
        protect : bool, default=False
            Whether the returned string should be protected with parentheses, if necessary.

            A constant value is typically already protected, so this parameter should not take
            effect for constants.
        **kwargs : Any
            Additional keyword arguments to customize the formatting behavior. Not used here.

        Returns
        -------
        str
            The string representation of the constant.
        """
        if protect and self.needs_protection:
            return f"({self.name})"
        return self.name

    def reinit(self, deep: bool = False) -> Self:
        """
        Reinitialize the constant and get a new non-singleton instance (new object identity),
        regardless of immutability. The new instance should have the same core attributes.

        Parameters
        ----------
        deep : bool, default=False
            Whether to create a deep copy of the constant. This parameter is ignored since the new
            copy should always be a deep copy.

        Returns
        -------
        Self
            A new **non-singleton** instance of the constant with the same core attributes.
        """
        return self.__class__(
            value=self.value,
            name=self._name,
            needs_protection=self.needs_protection,
            singleton=False,
        )

    def __repr__(self) -> str:
        """
        Return a string representation of the constant.

        Returns
        -------
        str
            A string representation of the constant.
        """
        return (
            f"Constant(value={self.value}, name={self._name}, needs_protection="
            f"{self.needs_protection}, singleton={self.is_singleton})"
        )

    def __eq__(self, other: object) -> bool:
        """
        Check if two constants are equal. Two constants are only equal if they are of the same type
        and have the same value.

        Parameters
        ----------
        other : object
            The other object to compare against.

        Returns
        -------
        bool
            True if the constants are equal, False otherwise.
        """
        if isinstance(other, Constant) and self.value == other.value:
            return True
        return False
