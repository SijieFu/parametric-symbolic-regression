import numpy as np
from numpy.typing import NDArray

from psr import Expression
from psr.func_unit import Add, X1, X2, C1, One


def test_expression():
    # Create Expression objects
    add1: Expression[NDArray] = Expression(Add)
    add2: Expression[NDArray] = Expression(Add)
    x1: Expression[NDArray] = Expression(X1)
    x2: Expression[NDArray] = Expression(X2)
    c1: Expression[NDArray] = Expression(C1)
    one: Expression[NDArray] = Expression(One)

    # Build the expression tree
    # add1: (X2 + 1) + C1
    add1.add_child(add2, validate=False)
    add1.add_child(c1, validate=False)
    add2.add_child(x2, validate=False)
    add2.add_child(one, validate=False)

    # Refresh the expression
    add1.refresh()

    # Test the format method
    formatted_expression = add1.format()
    assert formatted_expression == "(X2 + 1) + C1", "Expression format is incorrect"

    # Test the evaluation of the expression
    X = np.array([[1, 2], [3, 4], [5, 6]])
    C = np.array([-5, 10])
    result = add1(X, C)
    assert np.allclose(result, [-2, 0, 2]), "Expression evaluation is incorrect"

    # Test the fitting process
    answer = 3.14159
    X = np.random.random((10, 2))
    y = X[:, 1] + answer + 1
    _, fit_result = add1.fit(X, y, return_result=True)
    assert fit_result is not None, "Fitting should return a result"
    assert np.isclose(answer, fit_result.x[0]), "Fitting result is incorrect"

    print("All tests passed!")


if __name__ == "__main__":
    test_expression()
