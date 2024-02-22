"""
Author: Abhishek Anil Deshmukh
Library
"""
import numpy as np
from numpy import sqrt, e
from math import log as ln

def print_row(data, line=0, decimals=6):
    for point in data:
        if type(point) == float:
            point = round(point, decimals)
        print(f"{point}", end="\t")
    print("\n" * (line > 0) + "_" * line, end="\n")


def save_plot(plt, x_label, y_label, title, file_name, clean=True):
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend()
    plt.savefig(file_name)
    if clean:
        plt.clf()


def derivative(f, h=10 ** -4):
    """
    Returns a function for numerical derivative of f
    """

    def df_dx(x, h=h):
        return (f(x + h) - f(x - h)) / (2 * h)

    return df_dx


def newton_raphson_root_finder(
        f, x_0, ϵ=10 ** -4, iter_limit=100, verbose=False,
):
    err = []
    iteration = []
    df_dx = derivative(f)
    x = x_0
    x_old = x + 1  # just to start
    iter_count = 0
    while abs(x_old - x) > ϵ and iter_count < iter_limit:
        x_old = x
        x = x - (f(x) / df_dx(x))
        if verbose:
            print(iter_count, round(abs(x_old - x), 6))
        iter_count += 1
        err.append(abs(x_old - x))
        iteration.append(iter_count)
    return x, err, iteration


def bracket_roots(f, a, b, iter_limit=12, beta=1.5):
    """
    Return (a, b) if successful
    Returns (0, 0) if isn't abel to bracket in the iter_limit
    """
    if a > b:  # just in case the brackets were flipped
        a, b = b, a

    iter_count = 0  # keeping a count on iterations
    while f(a) * f(b) > 0:
        print(
            "Info: Trying to generate new brackets\n" * (iter_count == 0),
            end="",
        )
        if abs(f(a)) < abs(f(b)):
            a = a - beta * (b - a)
        else:
            b = b + beta * (b - a)
        iter_count += 1
        if iter_count > iter_limit:
            print("Couldn't bracket, please try a better guess")
            return 0, 0
    return a, b


def bisection_root_finder(
        f,
        a,
        b,
        ϵ=10 ** -4,
        bisection_iter_limit=100,
        new_brackets_iter_limit=12,
        beta=1.5,
        verbose=False,
):
    err = []
    iteration = []
    # Updating the brackets, in case the root doesn't lie in them
    a, b = bracket_roots(f, a, b, new_brackets_iter_limit, beta)
    if (a, b) == (0, 0):
        return

    # Covering trivial cases
    if f(a) == 0:
        return a
    elif f(b) == 0:
        return b

    # Better safe than sorry
    if abs(b - a) < ϵ:
        print("update ϵ, the provided brackets are too close")
        return

    # Onto bisection
    iter_count = 0  # keeping a count on iterations
    c = 1
    while abs(b - a) > ϵ and iter_count < bisection_iter_limit:
        c_old = c
        c = (a + b) / 2
        prod = f(a) * f(c)  # so that this isn't evaluated twice
        if prod < 0:
            b = c
        elif prod > 0:
            a = c
        else:  # case c is the root
            return c
        iter_count += 1
        if verbose and iter_count > 1:
            print(iter_count, round(abs(c_old - c), 6))
        err.append(abs(c_old - c))
        iteration.append(iter_count)
    return c, err, iteration


def regular_falsi_root_finder(
        f,
        a,
        b,
        ϵ=10 ** -4,
        falsi_iter_limit=100,
        new_brackets_iter_limit=12,
        beta=1.5,
        verbose=False,
):
    err = []
    iteration = []
    # Updating the brackets, in case the root doesn't lie in them
    a, b = bracket_roots(f, a, b, new_brackets_iter_limit, beta)
    if (a, b) == (0, 0):
        return

    # Covering trivial cases
    if f(a) == 0:
        return a
    elif f(b) == 0:
        return b

    # regular falsi
    iter_count = 0
    c = 1
    while abs(f(c)) > ϵ and iter_count < falsi_iter_limit:
        c_old = c
        c = b - (((b - a) * f(b)) / (f(b) - f(a)))
        prod = f(a) * f(c)
        if prod < 0:
            b = c
        elif prod > 0:
            a = c
        # in case prod is zero then just continue
        iter_count += 1
        if verbose and iter_count > 1:
            print(iter_count, round(abs(c_old - c), 6))
        err.append(abs(c_old - c))
        iteration.append(iter_count)
    return c, err, iteration


def polynomial(a):
    """Generates polynomial function from a list of coefficients"""
    return lambda x: sum(a_i * pow(x, i) for i, a_i in enumerate(a))


def synthetic_division(coefficients, divisor):
    coefficients = coefficients[::-1]
    quotient = []
    quotient.append(coefficients[0])
    for i in range(1, len(coefficients)):
        quotient.append(coefficients[i] + (divisor * quotient[-1]))
    return quotient[0:-1][::-1]


def laguerre(f, order, alpha, ϵ=10 ** -4):
    df_dx = derivative(f)
    d2f_dx2 = derivative(df_dx)

    alpha_old = alpha + 1  # just to start
    while abs(alpha_old - alpha) > ϵ:
        G = df_dx(alpha) / f(alpha)
        H = G * G - (d2f_dx2(alpha) / f(alpha))
        deno_last_term = ((order - 1) * (order * H - G * G)) ** (1 / 2)
        deno_sum = G + deno_last_term
        deno_diff = G - deno_last_term
        deno = deno_sum
        if abs(deno_diff) > abs(deno_sum):
            deno = deno_diff
        a = order / deno  # this is less readable but its faster than if-else
        alpha_old = alpha
        alpha -= a
    return alpha


def roots_using_laguerres_and_synthetic_division(
        coefficients, ϵ=10 ** -4, guess=1.0
):
    """
    Parameters :
        - array of coefficients in ascending order of power
            3*x**2 + 2*x - 4  => [-4, 2, 1]
        - ϵ the tolerence
        - an optional guess
    """
    order = len(coefficients) - 1
    roots = []
    for i in range(order):
        f = polynomial(coefficients)
        root = laguerre(f, order, guess, ϵ)
        coefficients = synthetic_division(coefficients, root)
        order = len(coefficients) - 1
        roots.append(root)
    return roots


def augment(matrix, vector, to_right=False):
    """
    params: matrix, vector, to_right=False
    returns the augmented matrix
    """
    try:
        for i in range(len(matrix)):
            if to_right:
                matrix[i].insert(0, vector[i])
            else:
                matrix[i].append(vector[i])
        return matrix
    except:  # sometimes the numpy ones don't act properly
        matrix = np.array(matrix)
        vector = np.array([vector])
        return np.hstack([matrix, vector.T])


def unaugment(matrix):
    """
    Takes in a matrix
    returns
        - the matrix after removing a vector from the left side
        - the vector from left side
    """
    try:
        vector = []
        for i in range(len(matrix)):
            vector.append(matrix[i].pop(-1))
        return matrix, vector
    except:
        return matrix[:][:-1], matrix[:][-1]


def multiply_matrices(a, b):
    a_cross_b = []
    for i in range(len(a)):
        a_cross_b.append([])
    for i in range(len(a)):
        for j in range(len(a)):
            a_cross_b[i].append(
                sum(map(lambda k: a[i][k] * b[k][j], range(len(a))))
            )
    return a_cross_b


def partial_pivot(matrix, partner=False):
    """
    Takes in a 2 matrices or vectr or combination
    returns same after partial pivoting of first
    """
    for i in range(len(matrix)):
        if matrix[i][i] == 0:
            for j in range(i + 1, len(matrix)):
                if (
                        abs(matrix[j][i]) > abs(matrix[i][i])
                        and "cache" not in locals()
                ):
                    cache = matrix[j]
                    matrix[j] = matrix[i]
                    matrix[i] = cache
                    if partner:
                        cache = partner[j]
                        partner[j] = partner[i]
                        partner[i] = cache
            if "cache" in locals():
                del cache

    try:
        if partner == False:
            return matrix
    except:
        pass
    return matrix, partner


def gauus_jordan(augmented_matrix):
    """Takes in an augmented matrix
    and return the same thing after applying Gauus Jordan
    """
    for row in range(len(augmented_matrix)):
        augmented_matrix = partial_pivot(augmented_matrix)
        pivot = augmented_matrix[row][row]
        for col in range(row, len(augmented_matrix[row])):
            augmented_matrix[row][col] = augmented_matrix[row][col] / pivot
        for row1 in range(len(augmented_matrix)):
            if row1 == row or augmented_matrix[row1][row] == 0:
                continue
            factor = augmented_matrix[row1][row]
            for col in range(row, len(augmented_matrix[row1])):
                augmented_matrix[row1][col] -= (
                        factor * augmented_matrix[row][col]
                )
    return augmented_matrix


def inverse_by_gauss_jordan(matrix):
    # augmenting it with a unitary matrix
    for i in range(len(matrix)):
        matrix = augment(matrix, ([0] * i + [1] + [0] * (len(matrix) - i - 1)))

    # An empty matrix to store the solution
    matrix_inverse = []
    for i in range(len(matrix)):
        matrix_inverse.append([])

    matrix = gauus_jordan(matrix)

    # unaugmenting to get the matrix to get the inverse
    for i in range(len(matrix)):
        matrix, vector = unaugment(matrix)
        matrix_inverse = augment(matrix_inverse, vector, True)
    return matrix_inverse


def crouts_decompose(A):
    for level in range(len(A)):  # diagonally which stage the algorithm is in

        for col in range(level, len(A)):  # the col for the Upper tri. matrix
            summation = 0
            for sum_term in range(0, level):  # the summation
                summation += A[sum_term][col] * A[level][sum_term]
            A[level][col] = A[level][col] - summation

        for row in range(level, len(A)):  # the row for the lower tri. matrix
            summation = 0
            for sum_term in range(0, level):  # the summation
                summation += A[sum_term][level] * A[row][sum_term]
            if row != level:
                A[row][level] = (A[row][level] - summation) / A[level][level]
    return A


def lu_decomposition(table):
    """
    LU decomposition (DO NOT USE alternative function crouts_decompose)
    :param table: (numpy array) The matrix to decompose
    :return:
    L: (numpy array) *Lower* from the LU decomposition
    U: (numpy array) *Upper* from the LU decomposition
    """
    rows, columns = np.shape(table)
    lower = np.zeros((rows, columns))
    upper = np.zeros((rows, columns))
    for i in range(columns):
        for j in range(i):
            total = 0
            for k in range(j):
                total += lower[i][k] * upper[k][j]
            lower[i][j] = (table[i][j] - total) / upper[j][j]
        lower[i][i] = 1
        for j in range(i, columns):
            total = 0
            for k in range(i):
                total += lower[i][k] * upper[k][j]
            upper[i][j] = table[i][j] - total
    return lower, upper


def forward_substitution(matrix, rhs):
    solution = np.zeros(len(matrix))
    for row in range(len(matrix)):
        summation = 0
        for sum_term in range(row):
            summation += matrix[row][sum_term] * solution[sum_term]
        solution[row] = rhs[row] - summation
    return solution


def backward_substitution(matrix, rhs):
    solution = np.zeros(len(matrix))
    for row in range(1, len(matrix) + 1):
        summation = 0
        for sum_term in range(1, row + 1):
            summation += matrix[-row][-sum_term] * solution[-sum_term]
        solution[-row] = (rhs[-row] - summation) / matrix[-row][-row]
    return solution


def inverse_by_decomposition(matrix):
    # checking if invertible
    A = matrix.copy()
    Identity = [[0] * len(A)]
    A, Identity = partial_pivot(A, Identity)
    crouts_decompose(A)
    determinant = 1
    for i in range(len(A)):
        determinant *= A[i][i]
    if determinant == 0:
        print("The matrix is non-invertible")
        return

    # INVERTING
    print("The matrix is invertible")

    # empty matrix for storing the solution
    matrix_inverse = []
    for i in range(len(A)):
        matrix_inverse.append([])

    # unaugmenting identity matrix rows, one row at a time then "inverting" and
    # augmenting them into the solution
    for i in range(len(A)):
        Identity, left_part = unaugment(Identity)
        Y = forward_substitution(A, left_part)  # forward substitution
        X = backward_substitution(A, Y)  # backward substitution
        matrix_inverse = augment(matrix_inverse, X, True)
    return matrix_inverse


def solve_using_lu_crout_decomposition(matrix, rhs):
    crouts_decompose(matrix)
    # matrix, rhs = partial_pivot(matrix, rhs)
    Y = forward_substitution(matrix, rhs)
    solution = backward_substitution(matrix, Y)
    return solution


def cholesky_decompose(A):
    n = len(A)
    lower = np.zeros_like(A)
    for i in range(n):
        for j in range(i + 1):
            summation = 0
            if j == i:
                for k in range(j):
                    summation += pow(lower[j][k], 2)
                lower[j][j] = sqrt(A[j][j] - summation)
            else:
                for k in range(j):
                    summation += (lower[i][k] * lower[j][k])
                if lower[j][j] > 0:
                    lower[i][j] = (A[i][j] - summation) / lower[j][j]
    return lower


def solve_using_cholesky_decomposition(matrix, rhs):
    matrix = cholesky_decompose(matrix)
    Y = forward_substitution(matrix, rhs)
    solution = backward_substitution(matrix.T, Y)
    return solution


def dot_prod(a, b):
    return sum([a[i]*b[i] for i in range(len(a))])


def solve_by_gauss_seidel(A, rhs, tol=1e-6, max_iter=1000):
    """
    Solve a system of linear equations using Gauss-Seidel method.
    :param A: Matrix of coefficients
    :param rhs: Vector of right hand side values
    :param tol: Tolerance for convergence
    :param max_iter: Maximum number of iterations
    :return: Vector of solution values
    """
    n = len(A)
    x = np.zeros(n)
    for _ in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            s1 = dot_prod(A[i, :i], x_new[:i])
            s2 = dot_prod(A[i, i + 1:], x[i + 1:])
            x_new[i] = (rhs[i] - s1 - s2) / A[i, i]

        if np.allclose(x, x_new, atol=tol):
            break

        x = x_new

    return x


def eigen_value_by_power_method(matrix, x=None, tolerance=0.001, max_iter=1000):
    def abs_max_elem(vec):
        largest = vec[0]
        for i in range(len(vec)):
            if largest < abs(vec[i]):
                largest = vec[i]
        return largest

    def dot(matrix_, vec):
        ans = []
        for i in range(len(matrix_)):
            ans.append(sum(matrix_[i][j] * vec[j] for j in range(len(matrix_))))
        return ans

    def max_elem(vec):
        largest = vec[0]
        for i in range(len(vec)):
            if largest < vec[i]:
                largest = vec[i]
        return largest

    if x is None: x = np.ones(len(matrix))
    count = 0
    lambda_1 = 0
    while count < max_iter:
        x_new = dot(matrix, x)
        lambda_1_new = abs_max_elem(x_new)
        x_new = x_new / max_elem(x_new)
        deviation = x - x_new
        x = x_new
        if abs(lambda_1_new - lambda_1) < tolerance:
            break
        lambda_1 = lambda_1_new
    return lambda_1_new, x


def multiple_eigen_values_by_power_method(matrix, x=None, n=1, tolerance=0.001, max_iter=1000):
    print()
    if x is None: x = np.ones(len(matrix))
    evals = []
    evecs = []
    eval, evec = eigen_value_by_power_method(matrix, tolerance=tolerance, max_iter=max_iter)
    print(eval, evec)
    evals.append(eval)
    evecs.append(evecs)
    for i in range(1, n):
        evec = evec / np.linalg.norm(evec)
        evec = np.array([evec])
        matrix = matrix - eval * np.outer(evec, evec)
        eval, evec = eigen_value_by_power_method(matrix, x=x, tolerance=tolerance, max_iter=max_iter)
        evals.append(eval)
        evecs.append(evec)
    Eval=max(evals)
    Evec=max(evecs)
    return Eval,Evec,evals, evecs


from random import random


def midpoint_integral(f, lower_bound, upper_bound, parts, *args):
    """
    parameters:
    - f: function to integrate
    - lower_bound: point to integrate from
    - upper_bound: point to integrate to
    - parts: the number of parts to integrate into
    returns:
    - integral: the float for the value of the integral
    """
    h = (upper_bound - lower_bound) / parts
    integral = 0
    for i in range(parts):
        integral += h * f(((2 * lower_bound) + (2 * i + 1) * h) / 2, *args)
    return integral


def trapezoidal_integral(f, lower_bound, upper_bound, parts, *args):
    """
    parameters:
    - f: function to integrate
    - lower_bound: point to integrate from
    - upper_bound: point to integrate to
    - parts: the number of parts to integrate into
    returns:
    - integral: the float for the value of the integral
    """
    h = (upper_bound - lower_bound) / parts
    integral = 0
    for i in range(parts):
        integral += (h / 2) * (
                f(lower_bound + (i * h), *args)
                + f(lower_bound + ((i + 1) * h), *args)
        )
    return integral


def simpsons_integral(f, lower_bound, upper_bound, parts, *args):
    """
    parameters:
    - f: function to integrate
    - lower_bound: point to integrate from
    - upper_bound: point to integrate to
    - parts: the number of parts to integrate into
    returns:
    - integral: the float for the value of the integral
    """
    h = (upper_bound - lower_bound) / parts
    integral = f(lower_bound, *args) + f(upper_bound, *args)
    for i in range(1, parts):
        factor = 4 if i % 2 else 2
        integral += factor * f(lower_bound + i * h, *args)
    integral *= h / 3
    return integral


def monte_carlo_integral(f, lower_bound, upper_bound, parts):
    """
    parameters:
    - f: function to integrate
    - lower_bound: point to integrate from
    - upper_bound: point to integrate to
    - parts: the number of parts to integrate into
    returns:
    - integral: the float for the value of the integral
    """
    integral = 0
    width = upper_bound - lower_bound
    h = width / parts
    for i in range(parts):
        integral += f(width * random() + lower_bound) * h
    return integral


# Linear fit
def linear_fit(xs, ys):
    # y = c + m * x
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    m = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(len(xs))) / sum(
        (xs[i] - mean_x) ** 2 for i in range(len(xs))
    )
    c = mean_y - m * mean_x
    return c, m


# exponential fit
def exponential_fit(xs, ys):
    # y = a * e**(p * x)

    # transforming data into linear by taking log
    ys = list(map(ln, ys))

    # linear fit
    c, m = linear_fit(xs, ys)

    # transforming back to exponentials
    a = e ** c
    p = m
    return a, p


def pearsons_r(xs, ys):
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)

    r = sqrt(sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(len(xs))) ** 2 /
             (sum((xs[i] - mean_x) ** 2 for i in range(len(xs))) * sum
             ((ys[i] - mean_y) ** 2 for i in range(len(ys)))))
    return r


def print_matrix(matrix):
    """Only matrices, do not send vectors
    """
    print("┌    " + "\t" * (len(matrix[0]) - 1), end="     ┐\n")
    for i in range(len(matrix)):
        print("|", end="")
        for j in range(len(matrix[i])):
            print(
                "\t" * (j != 0),
                end=(" " * (matrix[i][j] >= 0) + str(matrix[i][j]) + " "),
            )
        print("|")
    print("└    " + "\t" * (len(matrix[0]) - 1), end="     ┘\n")


def parse_matrix(file_name, delimiter=" "):
    """
    Takes in file name, and delimiter(default is " ")
    returns matrix or vector depending on what is in the file
    """
    matrix = []
    with open(file_name, "r") as matrix_file:
        matrix_string = matrix_file.readlines()
    for line in matrix_string:
        if len(line.strip()) == 0 or line[0] == "#": continue  # skipping comments and empty line
        row = list(map(lambda i: float(i) * 1.0, line.split(delimiter)))
        matrix.append(row[0] if len(row) == 1 else row)
    return matrix


def matrix(rows, cols, value=0.0):
    """
    Return a matrix full of given value(default=0) and dimensions
    """
    return [([value] * cols) for i in range(rows)]


def unit(size):
    """Returns a unit vector of size `size`
    """
    unit_matrix = matrix(size, size, 0.0)
    for i in range(size):
        unit_matrix[i][i] = 1.0
    return unit_matrix


def forward_euler(dy_dx, x_range, initial=(0, 0), dx=0.01):
    """
    parameters:
    - dy_dx: function
    - x_range: tuple - (x_min, x_max) the range of over which the value of
        the function is required
    - initial=(0, 0): tuple - values at some point
    - dx=0.01: float - dx
    returns:
    - xs: list of integers of values for x
    - ys: list of integers of values for corresponding y
    """
    xs = [initial[0]]
    ys = [initial[1]]
    x_min, x_max = x_range

    # towards +ve x direction
    x, y = initial
    while x < x_max:
        prev_x = x
        prev_y = y
        x = prev_x + dx
        y = prev_y + dx * dy_dx(prev_x, prev_y)
        xs.append(x)
        ys.append(y)

    # towards -ve x direction
    x, y = initial
    while x > x_min:
        prev_x = x
        prev_y = y
        x = prev_x - dx
        y = prev_y - dx * dy_dx(prev_x, prev_y)
        xs.insert(0, x)
        ys.insert(0, y)

    # removing xs which are not in x_range
    if x_min > initial[0]:
        for i in range(len(xs)):
            if xs[i] < x_min:
                continue
            else:
                xs = xs[i:]
                break
    if x_max < initial[0]:
        for i in range(len(xs)):
            if xs[-1] > x_max:
                continue
            else:
                xs = xs[:i]
                break

    return xs, ys


def runge_kutta_4(dy_dx, x_range, initial=(0, 0), dx=0.01):
    """
    parameters:
    - dy_dx: function
    - x_range: tuple - (x_min, x_max) the range of over which the value of
        the function is required
    - initial=(0, 0): tuple - values at some point
    - dx=0.01: float - dx
    returns:
    - xs: list of integers of values for x
    - ys: list of integers of values for corresponding y
    """
    xs = [initial[0]]
    ys = [initial[1]]
    x_min, x_max = x_range
    # towards +ve x direction
    while xs[-1] < x_max:
        x = xs[-1]
        y = ys[-1]
        k1 = dx * dy_dx(x, y)
        k2 = dx * dy_dx(x + (dx / 2), y + (k1 / 2))
        k3 = dx * dy_dx(x + (dx / 2), y + (k2 / 2))
        k4 = dx * dy_dx(x + dx, y + k3)
        new_x = x + dx
        new_y = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        xs.append(new_x)
        ys.append(new_y)

    # towards -ve x direction
    while xs[0] > x_min:
        x = xs[0]
        y = ys[0]
        k1 = dx * dy_dx(x, y)
        k2 = dx * dy_dx(x - (dx / 2), y - (k1 / 2))
        k3 = dx * dy_dx(x - (dx / 2), y - (k2 / 2))
        k4 = dx * dy_dx(x - dx, y - k3)
        new_x = x - dx
        new_y = y - (k1 + 2 * k2 + 2 * k3 + k4) / 6
        xs.insert(0, new_x)
        ys.insert(0, new_y)

    # removing xs which are not in x_range
    if x_min > initial[0]:
        for i in range(len(xs)):
            if xs[i] < x_min:
                continue
            else:
                xs = xs[i:]
                break
    if x_max < initial[0]:
        for i in range(len(xs)):
            if xs[-1] > x_max:
                continue
            else:
                xs = xs[:i]
                break

    return xs, ys


def shooting_method(
        dz_dx, root1, root2, ode_solver="rk4", iteration_limit=10, dx=0.01, diff=False
):
    """
    parameters:
    dz_dx: function, where x = dy/dx
    root1: (x, y), one boundary
    root2: (x, y), second boundary
    ode_solver="rk4": other option is forward_euler
    iteration_limit=10: int
    dx=0.01: float
    diff=False: boolean, if set to True will return discretely defined dy_dx function as well
    """
    if ode_solver == "rk4":
        ode_solve = runge_kutta_4
    elif ode_solver == "forward_euler":
        ode_solve = forward_euler
    iteration_count = 0
    guess1 = [root1[0], 1]
    guess2 = [root1[0], -1]
    if root2[1] != 0:
        ys = [0]
    else:
        ys = [1]
    xs = [0]
    while (
            abs(ys[-1] - root2[1]) >= 10 ** -13
            and iteration_count < iteration_limit
    ):
        if iteration_count == 0:
            guess = guess1.copy()
        elif iteration_count == 1:
            guess1.append(ys[-1])
            guess = guess2.copy()
        else:
            if iteration_count == 2:
                guess2.append(ys[-1])
            else:
                guess1[2] = ys[-1]
            # generating new guess
            guess = guess1[1] + (guess2[1] - guess1[1]) * (
                    root2[1] - guess1[2]
            ) / (guess2[2] - guess1[2])
            guess1[1] = guess
            guess = guess1
        xs, zs = ode_solve(
            dz_dx,
            (guess[0] - dx, root2[0] + dx),
            (guess[0], guess[1]),
            dx=dx / 2,
        )
        xs = list(map(lambda x: round(x, 6), xs))

        def dy_dx(x, y):
            return zs[xs.index(round(x, 6))]

        xs, ys = ode_solve(dy_dx, (guess[0], root2[0]), root1, dx=dx)
        iteration_count += 1
    if diff:
        return xs, ys, dy_dx
    else:
        return xs, ys


def lcg_rng(n=100, a=1103515245, c=12345, m=2 ** 32, seed=100):
    """
    LCG random number generator. The default values are from gcc.
    :param n: number of random numbers to return
    :param a: multiplier (0<a<m)
    :param c: increment (0<c<m)
    :param m: the divider default value is fine
    :param seed:
    :return:
        X: (numoy array) list of random numbers
    """
    X = np.zeros(n)
    X[0] = seed
    for i in range(1, n):
        X[i] = (a * X[i - 1] + c) % m
    return X / m


def coupled_rk4(f, x0, y0, xn, steps):
    """

    :param f: (function) Function which return the numpy array of differentials
    :param x0: (int|double) Initial value of x
    :param y0: (numpy array) Initial value of differentials
    :param xn: (int|double) The value of x to calculate the value of the system
    :param steps: (int) The number of steps to take
    :return:
        yn: (numpy array) value of the system at xn
    """
    h = (xn - x0) / steps

    for i in range(steps):
        k1 = h * (f(x0, y0))
        k2 = h * (f((x0 + h / 2), (y0 + k1 / 2)))
        k3 = h * (f((x0 + h / 2), (y0 + k2 / 2)))
        k4 = h * (f((x0 + h), (y0 + k3)))
        k = (k1 + 2 * k2 + 2 * k3 + k4) / 6
        yn = y0 + k
        y0 = yn
        x0 = x0 + h

    return yn


class DotProd:
    @staticmethod
    def mat_vec(matrix, vector):
        ans = []
        for i in range(len(matrix)):
            ans.append(sum(matrix[i][j] * vector[j] for j in range(len(matrix))))
        return ans

    @staticmethod
    def vec_vec(vec1, vec2):
        ans = []
        for i in range(len(vec1)):
            ans.append(vec1[i] * vec2[i])
        return ans


def integrate_by_gaussian_quadrature(f, a, b, numweights):
    weights = {
        "1": [[0, 2]],
        "2": [[1 / sqrt(3), 1], [-1 / sqrt(3), -1]],
        "3": [[0, 8 / 9], [sqrt(3 / 5), 5 / 9], [-sqrt(3 / 5), 5 / 9]],
        "4": [[0.339981043, 0.652145154], [-0.339981043, 0.652145154],
              [0.861136311, 0.347854845], [-0.861136311, 0.347854845]],
        "5": [[0, 0.568888889],
              [0.538469310, 0.478628670], [-0.538469310, 0.478628670],
              [0.906179845, 0.236926885], [-0.906179845, 0.236926885]],
        "6": [[0.932369514, 0.171324492], [-0.932369514, 0.171324492],
              [0.661209386, 0.360761573], [-0.661209386, 0.360761573],
              [0.238619186, 0.467913934], [-0.238619186, 0.467913934]]
    }
    weights = np.array(weights[str(numweights)])
    x = weights[:, 0]
    w = weights[:, 1]
    vals = np.array(list(map(f, (b - a) * x / 2 + (a + b) / 2)))
    return 0.5 * (b - a) * np.sum(DotProd.vec_vec(w, vals))


class PartialDifferentialEquationSolver:
    # This is for 2D
    def __init__(self, dt, dx, k, u):
        self.alpha = k * dt / dx ** 2
        self.u = u

    def implicit_back(self):
        u = self.u
        for i in range(1, np.shape(u)[0] - 1):
            for j in range(np.shape(u)[1] - 1, 0, -1):
                u[i, j - 1] = -self.alpha * (u[i + 1, j] + u[i - 1, j]) + (1 + 2 * self.alpha) * u[i, j]
        self.u = u
        return u

    def implicit(self):
        u = self.u
        A = np.zeros((np.shape(u)[0], np.shape(u)[0]))
        for i in range(np.shape(A)[0]):
            for j in range(np.shape(A)[1]):
                A[i, j] = -self.alpha * ((i + 1) == j + (i - 1) == j) + (1 + 2 * self.alpha) * (i == j)
        A[0, 0] = A[-1, -1] = 1
        invA = np.array(inverse_by_gauss_jordan(A.tolist()))

        for j in range(1, np.shape(u)[1]):
            u[:, j] = DotProd().mat_vec(invA, u[:, j - 1])
        self.u = u
        return u

    def explicit(self):
        u = self.u
        for i in range(1, np.shape(u)[0] - 1):
            for j in range(np.shape(u)[1] - 1):
                u[i, j + 1] = self.alpha * (u[i + 1, j] + u[i - 1, j]) + (1 - 2 * self.alpha) * u[i, j]
        self.u = u
        return u


class PartialDifferentialEquationSolver1D:
    # This is for 1D
    def __init__(self, dt, dx, k, u):
        self.alpha = k * dt / dx ** 2
        self.u = u

    def explicit(self, steps):
        u = self.u
        for j in range(steps):

            for i in range(1, len(self.u) - 1):
                u[i] = self.u[i] + self.alpha * (self.u[i + 1] - 2 * self.u[i] + self.u[i - 1])

            # setting ends to 0 at all times
            u[0] = 0
            u[-1] = 0
            self.u = u
        return u


def chebyshev(n_, x_):
    if n_ == 0:
        return 1
    elif n_ == 1:
        return 2 * x_ - 1
    elif n_ == 2:
        return 8 * x_ ** 2 - 8 * x_ + 1
    elif n_ == 3:
        return 32 * x_ ** 3 - 48 * x_ ** 2 + 18 * x_ - 1


def legendre(n_, x):
    if n_ == 0:
        return 1
    elif n_ == 1:
        return x
    elif n_ == 2:
        return 1 / 2 * (3 * x ** 2 + 1)
    elif n_ == 3:
        return 1 / 2 * (5 * x ** 3 - 3 * x)
    elif n_ == 4:
        return 1 / 8 * (35 * x ** 4 - 30 * x ** 2 + 3)
    elif n_ == 5:
        return 1 / 8 * (63 * x ** 5 - 70 * x ** 3 + 15 * x)
    elif n_ == 6:
        return 1 / 16 * (231 * x ** 6 - 135 * x ** 4 + 105 * x ** 2 - 5)


def polynomial_fit(x, y, yerr, n=2, type="polynomial"):
    if type == "polynomial":
        base_function = lambda x_, n_: x_ ** n_
    elif type == "chebyshev":
        base_function = chebyshev
    elif type == "legendre":
        base_function = legendre

    A = np.zeros((n + 1, n + 1))
    a = np.zeros(n + 1)
    for i in range(n + 1):
        for j in range(n + 1):
            a[j] = sum((base_function(j, x) * y) / yerr ** 2)
            A[i, j] = np.sum(base_function(i, x) * base_function(j, x) / yerr ** 2)
    return solve_using_lu_crout_decomposition(A, a)


def total_legendre(params, x):
    val = 0
    for i in range(len(params)):
        val += params[i] * legendre(i, x)
    return val
