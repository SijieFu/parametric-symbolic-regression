import pytest

from psr.collection import PSRCollection
from psr.base.func_unit import FuncUnit, Operation, Variable, Constant, DelayedConstant


def test_collection():
    psr_collection = PSRCollection()

    with pytest.raises(ValueError):
        psr_collection.variables.select()

    psr_collection.variables.express_add(5)

    choice_1 = psr_collection.iselect(42)
    assert isinstance(choice_1, FuncUnit), "Selected item should be a FuncUnit"

    choice_2 = psr_collection.iselect(42)
    assert choice_1 == choice_2, "Selections with the same seed should be identical"
    assert choice_1 is not choice_2, "Selections should return new instances"

    # repeat again to reduce random success probability
    choice_3 = psr_collection.iselect(42)
    assert choice_1 == choice_3, "Selections with the same seed should be identical"

    choice_4 = psr_collection.pselect(42)
    assert choice_4.arity > 0, "pselect should return a FuncUnit with arity > 0"

    choice_5 = psr_collection.nselect(42)
    assert choice_5.arity == 0, "nselect should return a FuncUnit with arity == 0"
