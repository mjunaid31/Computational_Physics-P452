import numpy as np
import matplotlib as plt
import math
import random
from tabulate import tabulate

#1. Bisection root finding
#2. Regula falsi
#3. Newton Rapson
#4. Secant 
#5. Fixed point

#1 
def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """
    Find a root of the function f in the interval [a, b] using the bisection method.
    
    Parameters:
        f (function): The function whose root needs to be found.
        a (float): Lower bound of the interval.
        b (float): Upper bound of the interval.
        tol (float): Tolerance for the root.
        max_iter (int): Maximum number of iterations.
        
    Returns:
        root (float): Approximated root of the function.
        num_iterations (int): Number of iterations taken to find the root.
    """
    assert f(a) * f(b) < 0, "The function must have opposite signs at the endpoints."

    num_iterations = 0
    while (b - a) / 2 > tol and num_iterations < max_iter:
        c = (a + b) / 2
        if f(c) == 0:
            return c, num_iterations
        elif f(a) * f(c) < 0:
            b = c
        else:
            a = c
        num_iterations += 1

    root = (a + b) / 2
    return root, num_iterations

#2
def regula_falsi_method(f, a, b, tol=1e-6, max_iter=100):
    """
    Find a root of the function f in the interval [a, b] using the regula falsi method.
    
    Parameters:
        f (function): The function whose root needs to be found.
        a (float): Lower bound of the interval.
        b (float): Upper bound of the interval.
        tol (float): Tolerance for the root.
        max_iter (int): Maximum number of iterations.
        
    Returns:
        root (float): Approximated root of the function.
        num_iterations (int): Number of iterations taken to find the root.
    """
    assert f(a) * f(b) < 0, "The function must have opposite signs at the endpoints."

    num_iterations = 0
    while num_iterations < max_iter:
        c = (a * f(b) - b * f(a)) / (f(b) - f(a))
        if abs(f(c)) < tol:
            break
        elif f(a) * f(c) < 0:
            b = c
        else:
            a = c
        num_iterations += 1

    root = (a * f(b) - b * f(a)) / (f(b) - f(a))
    return root, num_iterations

#3
def newton_raphson_method(f, df, x0, tol=1e-6, max_iter=100):
    """
    Find a root of the function f using the Newton-Raphson method.
    
    Parameters:
        f (function): The function whose root needs to be found.
        df (function): The derivative of the function f.
        x0 (float): Initial guess for the root.
        tol (float): Tolerance for the root.
        max_iter (int): Maximum number of iterations.
        
    Returns:
        root (float): Approximated root of the function.
        num_iterations (int): Number of iterations taken to find the root.
    """
    num_iterations = 0
    while num_iterations < max_iter:
        x1 = x0 - f(x0) / df(x0)
        if abs(x1 - x0) < tol:
            break
        x0 = x1
        num_iterations += 1

    return x1, num_iterations

#4.

def secant_method(f, x0, x1, tol=1e-6, max_iter=100):
    """
    Find a root of the function f using the Secant method.
    
    Parameters:
        f (function): The function whose root needs to be found.
        x0 (float): Initial guess for the root.
        x1 (float): Second initial guess for the root.
        tol (float): Tolerance for the root.
        max_iter (int): Maximum number of iterations.
        
    Returns:
        root (float): Approximated root of the function.
        num_iterations (int): Number of iterations taken to find the root.
    """
    num_iterations = 0
    while num_iterations < max_iter:
        x2 = x1 - f(x1) * (x1 - x0) / (f(x1) - f(x0))
        if abs(x2 - x1) < tol:
            break
        x0 = x1
        x1 = x2
        num_iterations += 1

    return x2, num_iterations

#5.
def fixed_point_iteration(g, x0, tol=1e-6, max_iter=100):
    """
    Find a fixed point of the function g using the Fixed-Point Iteration method.
    
    Parameters:
        g (function): The function whose fixed point needs to be found.
        x0 (float): Initial guess for the fixed point.
        tol (float): Tolerance for the fixed point.
        max_iter (int): Maximum number of iterations.
        
    Returns:
        fixed_point (float): Approximated fixed point of the function.
        num_iterations (int): Number of iterations taken to find the fixed point.
    """
    num_iterations = 0
    while num_iterations < max_iter:
        x1 = g(x0)
        if abs(x1 - x0) < tol:
            break
        x0 = x1
        num_iterations += 1

    return x1, num_iterations

#
def newton_raphson_multivar(f, df, x0, tol=1e-6, max_iter=100):
    """
    Find a root of the multivariable function f using the Newton-Raphson method.
    
    Parameters:
        f (function): The function whose root needs to be found. It should return a numpy array.
        df (function): The Jacobian matrix of f. It should return a numpy array representing the
                       first-order partial derivatives of f with respect to each variable.
        x0 (numpy array): Initial guess for the root.
        tol (float): Tolerance for the root.
        max_iter (int): Maximum number of iterations.
        
    Returns:
        root (numpy array): Approximated root of the function.
        num_iterations (int): Number of iterations taken to find the root.
    """
    num_iterations = 0
    while num_iterations < max_iter:
        delta_x = np.linalg.solve(df(x0), -f(x0))
        x0 += delta_x
        if np.linalg.norm(delta_x) < tol:
            break
        num_iterations += 1

    return x0, num_iterations

# Example usage:
# Define the multivariable function whose root needs to be found
def f(x):
    return np.array([x[0]**2 + x[1]**2 - 1, x[0] - x[1]])

# Define the Jacobian matrix of the function f
def df(x):
    return np.array([[2*x[0], 2*x[1]], [1, -1]])

# Define the initial guess for the root
x0 = np.array([0.5, 0.5])

# Find the root using the Newton-Raphson method for multivariables
root, num_iterations = newton_raphson_multivar(f, df, x0)

'''
# Example usage:
# Define the multivariable function whose root needs to be found
def f(x):
    return np.array([x[0]**2 + x[1]**2 - 1, x[0] - x[1]])

# Define the Jacobian matrix of the function f
def df(x):
    return np.array([[2*x[0], 2*x[1]], [1, -1]])

# Define the initial guess for the root
x0 = np.array([0.5, 0.5])

# Find the root using the Newton-Raphson method for multivariables
root, num_iterations = newton_raphson_multivar(f, df, x0)
'''

# Print the result
print("Approximated root:", root)
print("Number of iterations:", num_iterations)


#Midpoint Method integral
def midpoint_method(f, a, b, n):
    """
    Compute the definite integral of a function f using the midpoint method.
    
    Parameters:
        f (function): The function to integrate.
        a (float): Lower limit of integration.
        b (float): Upper limit of integration.
        n (int): Number of subintervals.
        
    Returns:
        integral (float): Approximated value of the definite integral.
    """
    dx = (b - a) / n  # Width of each subinterval
    integral = 0
    for i in range(n):
        midpoint = a + (i + 0.5) * dx  # Midpoint of the current subinterval
        integral += f(midpoint) * dx   # Approximate area of the current subinterval
    # Compute error estimate
    integral_finer = midpoint_method(f, a, b, 2*n)  # Compute integral with finer subdivision
    error_estimate = abs(integral_finer - integral) / 3  # Estimate the error as the difference between the results
    
    return integral, error_estimate

'''
# Example usage:
# Define the function to integrate
def f(x):
    return x**2

# Define the limits of integration and the number of subintervals
a = 0
b = 1
n = 10

# Compute the definite integral using the midpoint method
integral, error_estimate = midpoint_method(f, a, b, n)


# Print the result
print("Approximated integral using the midpoint method:", integral)
print("Error estimate:", error_estimate)
'''

#Trapezoidal method
'''def trapezoidal_method(f, a, b, n, max_depth=100):
    """
    Compute the definite integral of a function f using the trapezoidal rule.
    
    Parameters:
        f (function): The function to integrate.
        a (float): Lower limit of integration.
        b (float): Upper limit of integration.
        n (int): Number of subintervals.
        max_depth (int): Maximum recursion depth.
        
    Returns:
        integral (float): Approximated value of the definite integral.
        error_estimate (float): Estimate of the error associated with the approximation.
    """
    if max_depth == 0:
        raise RuntimeError("Maximum recursion depth exceeded.")
    
    dx = (b - a) / n  # Width of each subinterval
    x_values = [a + i * dx for i in range(n+1)]  # x values at the endpoints of subintervals
    integral = 0
    for i in range(n):
        integral += (f(x_values[i]) + f(x_values[i+1])) / 2 * dx  # Area of trapezoid
    
    # Compute error estimate
    integral_finer, _ = trapezoidal_method(f, a, b, 2*n, max_depth-1)  # Compute integral with finer subdivision
    error_estimate = abs(integral_finer - integral) / 3  # Estimate the error as the difference between the results
    
    return integral, error_estimate

# Example usage:
# Define the function to integrate
def f(x):
    return x**2

# Define the limits of integration and the number of subintervals
a = 0
b = 1
n = 10

# Compute the definite integral using the trapezoidal rule
integral, error_estimate = trapezoidal_method(f, a, b, n)

# Print the result
print("Approximated integral using the trapezoidal rule:", integral)
print("Error estimate:", error_estimate)
'''

#Simpson's method
def simpsons_method(f, a, b, n):
    """
    Compute the definite integral of a function f using Simpson's rule.
    
    Parameters:
        f (function): The function to integrate.
        a (float): Lower limit of integration.
        b (float): Upper limit of integration.
        n (int): Number of subintervals (must be even).
        
    Returns:
        integral (float): Approximated value of the definite integral.
    """
    if n % 2 != 0:
        raise ValueError("Number of subintervals must be even.")

    dx = (b - a) / n  # Width of each subinterval
    x_values = [a + i * dx for i in range(n+1)]  # x values at the endpoints of subintervals
    integral = f(a) + f(b)  # Initialize the integral with the values at the endpoints
    for i in range(1, n):
        if i % 2 == 0:
            integral += 2 * f(x_values[i])  # Multiply even-indexed function values by 2
        else:
            integral += 4 * f(x_values[i])  # Multiply odd-indexed function values by 4
    integral *= dx / 3  # Multiply by (dx/3) to get the final integral approximation
    
    return integral

# Example usage:
# Define the function to integrate
def f(x):
    return x**2

# Define the limits of integration and the number of subintervals
a = 0
b = 1
n = 10  # Must be even

# Compute the definite integral using Simpson's rule
integral = simpsons_method(f, a, b, n)

# Print the result
print("Approximated integral using Simpson's rule:", integral)


#Gausian Quadrature
def gaussian_quadrature(f,degree,a,b):
    #degree is the degree of the polynomial
    #a and b is the range(a to b)
    value=np. polynomial.legendre.leggauss(degree)
    roots=value[0]
    n=len(roots)
    weights=value[1]
    sum=0.0
    for i in range(n):
        y=((b-a)*0.5*roots[i])+((b+a)*.5)
        weightf=weights[i]*f(y)
        sum+=weightf
    val=(b-a)*0.5*sum
    #val is the final value after the integration
    return val

#Monte Carlo Integral
import numpy as np

def monte_carlo_integration(f, a, b, n):
    """
    Compute the definite integral of a function f using Monte Carlo integration.
    
    Parameters:
        f (function): The function to integrate.
        a (float): Lower limit of integration.
        b (float): Upper limit of integration.
        n (int): Number of random samples.
        
    Returns:
        integral (float): Approximated value of the definite integral.
    """
    random_samples = np.random.uniform(a, b, n)  # Generate n random samples between a and b
    integral = np.mean(f(random_samples)) * (b - a)  # Approximate integral as the mean of function values multiplied by (b - a)
    
    return integral
'''
# Example usage:
# Define the function to integrate
def f(x):
    return x**2

# Define the limits of integration and the number of random samples
a = 0
b = 1
n = 10000

# Compute the definite integral using Monte Carlo integration
integral = monte_carlo_integration(f, a, b, n)

# Print the result
print("Approximated integral using Monte Carlo integration:", integral)
'''

###Differential Equation###

#Forward Euler’s method(explicit)
#Euler method

def euler(f,x0,y0,xn,n):
    # Calculating step size
    h = (xn-x0)/n
    print('x0\ty0\tslope\tyn')
    print('------------------------------')
    for i in range(n):
        slope = f(x0, y0)
        yn = (y0) + (h) * slope
        print('%.4f\t%.4f\t%0.4f\t%.4f'% (x0,y0,slope,yn) )
        print('------------------------------')
        y0 = yn
        x0 = x0+h
    print('\nAt x=%.4f, y=%.4f' %(xn,yn))

#Predictor-Corrector

def predict(f,x0,y0,h):
    y1p= y0 + h*f(x0,y0)
    return y1p

def correct(f,x0,y0,x1,y1,h,e):

    y1c=y1
    while (abs(y1c - y1) > e+1):
        y1 = y1c
        y1c = y0 + 0.5 *h * (f(x0,y0)+f(x1,y1))
    return y1c

def printval(f,x,xn,y,h,e):
    while (x < xn):
        x1 = x + h
        y1p = predict(f,x, y, h)
        y1c = correct(f,x, y, x1, y1p, h, e)
        x = x1
        y = y1c
  
    # at every iteration first the value
    # of for next step is first predicted
    # and then corrected.
    print("The final value of y at x =",
                     int(x), "is :", y);

#or

def predictor_corrector(f, y0, a, b, h):
    n = int((b-a)/h)
    h = (b-a)/n
    xList = [(a + i*h) for i in range(n)]
    yList = [None] * n  # initializing yList
    yList[0] = y0
    print('x\ty')
    print('-----------------')
    for i in range(n-1):
        k1 = h*f(yList[i], xList[i])
        k2 = h*f(yList[i]+k1, xList[i+1])
        yList[i+1] = yList[i] + 0.5*(k1+k2)
        x=xList[i]
        y=yList[i]
        print('%.4f\t%.4f'% (x,y) )
        print('-----------------')
    return (xList, yList)

#RK-4
def rk4(f, x0, y0, xn, h):
    n = int((xn - x0) / h)
    table = [["x", "y"]]
    for i in range(n):
        k1 = h * f(x0, y0)
        k2 = h * f(x0 + h/2, y0 + k1/2)
        k3 = h * f(x0 + h/2, y0 + k2/2)
        k4 = h * f(x0 + h, y0 + k3)
        k = (k1 + 2*k2 + 2*k3 + k4) / 6
        y0 += k
        x0 += h
        table.append([round(x0, 4), round(y0, 4)])
    print(tabulate(table, headers="firstrow", tablefmt="grid"))

#Verlet, semi-implicit, Leapfrog, shooting method, finite element
    
#Velocity Verlet
def velocity_verlet(F,M,x, v, dt):
    # Calculate acceleration at the current position
    a = F(x) / M
    
    # Update velocity at half-time step
    v_half = v + 0.5 * a * dt
    
    # Update position at full-time step
    x += v_half * dt
    
    # Calculate acceleration at the updated position
    a_new = F(x) / M
    
    # Update velocity at full-time step
    v += 0.5 * (a + a_new) * dt
    
    return x, v

#PDE

#Matrix#
    
class Matrix:
    def __init__(self,lists):
        for i in range(len(lists)):
            if len(lists[i]) != len(lists[0]):
                print("Error")
        self.l=lists
        self.row=len(lists)
        self.col=len(lists[0])
        self.row_nos = len(lists)
        self.col_nos = len(lists[0]) if lists else 0
    def __getitem__(self,indices):
        return(self.l[indices[0]][indices[1]])
    def __setitem__(self,indices,newval):
        self.l[indices[0]][indices[1]]=newval
    def subm(self,r1,r2,c1,c2):
        X=[]
        for i in range(r2-r1+1):
            X+=[self.l[r1:r2+1][i][c1:c2+1]]
        return(Matrix(X))
    def show(self):
        for i in self.l:
            print(i)
    def Transpose(self):#Method defining the Transpose of a matrix
        C=[]
        for _ in range(len(self.l[0])):#Inverting the number of rows and columns
            C+=[[]]
        for i in range(len(self.l)):
            for j in range(len(self.l[i])):#appending the rows as columns
                C[j].append(self.l[i][j])
        return(Matrix(C))
    
'''# Create a matrix
matrix_data = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
]
matrix = Matrix(matrix_data)

# Access elements of the matrix
print(matrix[0, 0])  # Access element at row 0, column 0
print(matrix[1, 2])  # Access element at row 1, column 2

# Set value of an element
matrix[0, 0] = 10

# Get a submatrix
submatrix = matrix.subm(0, 1, 1, 2)

# Display the matrix
matrix.show()

# Compute the transpose of the matrix
transposed_matrix = matrix.Transpose()
'''

def Gaussinverse(m):
    b = np.zeros((m,2*m))
    # Reading matrix coefficients
    print('Enter Matrix Coefficients:')
    for i in range(m):
        for j in range(m):
            b[i][j] = float(input( 'b['+str(i)+']['+ str(j)+']='))

    # Augmenting Identity Matrix of Order n
    for i in range(m):        
        for j in range(m):
            if i == j:
                b[i][j+m] = 1

    # Applying Guass Jordan Elimination
    for i in range(m):
        if b[i][i] == 0.0:
            print("Enter differnt set of numbers")
            #sys.exit('Divide by zero detected!')
        else:
            for j in range(m):
                if i != j:
                    ratio = b[j][i]/b[i][i]

                    for k in range(2*m):
                        b[j][k] = b[j][k] - ratio * b[i][k]

    # Row operation to make principal diagonal element to 1
    for i in range(m):
        divisor = b[i][i]
        for j in range(2*m):
            b[i][j] = b[i][j]/divisor

    # Displaying Inverse Matrix
    print('\nINVERSE MATRIX IS:')
    for i in range(m):
        for j in range(m, 2*m):
            print(b[i][j], end='\t')
        print()

#Gaussinverse(2)
        
#Partial Pivot

def partialPivot(mtrx,pivnum):
    piv=mtrx[pivnum,pivnum]
    m=mtrx.row_nos   #number of rows
    n=mtrx.col_nos   #number of columns
    swp_nos=0
    if piv!=0:
        return(swp_nos)
    else:
        swp_nos+=1
        swap_row_ind=pivnum
        for i in range(pivnum,m):
            if mtrx[i,pivnum]>mtrx[swap_row_ind,pivnum]:
                swap_row_ind=i
        if mtrx[swap_row_ind,pivnum]==0:
            return("Unswappable zero pivot reached!")
        mtrx[pivnum,:],mtrx[swap_row_ind,:]=mtrx[swap_row_ind,:],mtrx[pivnum,:]
        return(swp_nos)
    
#Dot product
def Dot_pro(var1,var2):
   result = []  
   for i in range(len(var1)):
      row = []   
      for j in range(len(var2[0])):
         total=0
         for k in range(0,len(var1[0])):
            total += var1[i][k] * var2[k][j]
         row.append(total)
      result.append(row)

   return result


#LU decomposition
#Crout's
def luDecompositionC(mat, n):
 
    lower = [[0 for x in range(n)]
             for y in range(n)]
    upper = [[0 for x in range(n)]
             for y in range(n)]
 
    # Decomposing matrix into Upper
    # and Lower triangular matrix
    for i in range(n):
 
        # Upper Triangular
        for k in range(i, n):
 
            # Summation of L(i, j) * U(j, k)
            sum = 0
            for j in range(i):
                sum += (lower[k][j] * upper[j][i])
 
            # Evaluating U(i, k)
            lower[k][i] = mat[k][i] - sum
 
        # Lower Triangular
        for k in range(i, n):
            if (i == k):
                upper[i][i] = 1  # Diagonal as 1
            else:
 
                # Summation of L(k, j) * U(j, i)
                sum = 0
                for j in range(i):
                    sum += (lower[i][j] * upper[j][k])
 
                # Evaluating L(k, i)
                upper[i][k] = int((mat[i][k] - sum) /
                                  lower[i][i])
 
    # setw is for displaying nicely
    print("Lower Triangular\t\tUpper Triangular")
 
    # Displaying the result :
    for i in range(n):
 
        # Lower
        for j in range(n):
            print(lower[i][j], end="\t")
        print("", end="\t")

    
        # Upper
        for j in range(n):
            print(upper[i][j], end="\t")
        print("")
    
def ludeCsol(mat, LCr,UCr):
    Q= Dot_pro(mat, LCr)
    X= Dot_pro(Q, UCr)
    return X

def luDecompositionD(mat, n):
 
    lower = [[0 for x in range(n)]
             for y in range(n)]
    upper = [[0 for x in range(n)]
             for y in range(n)]
 
    # Decomposing matrix into Upper
    # and Lower triangular matrix
    for i in range(n):
 
        # Upper Triangular
        for k in range(i, n):
 
            # Summation of L(i, j) * U(j, k)
            sum = 0
            for j in range(i):
                sum += (lower[i][j] * upper[j][k])
 
            # Evaluating U(i, k)
            upper[i][k] = mat[i][k] - sum
 
        # Lower Triangular
        for k in range(i, n):
            if (i == k):
                lower[i][i] = 1  # Diagonal as 1
            else:
 
                # Summation of L(k, j) * U(j, i)
                sum = 0
                for j in range(i):
                    sum += (lower[k][j] * upper[j][i])
 
                # Evaluating L(k, i)
                lower[k][i] = int((mat[k][i] - sum) /
                                  upper[i][i])
 
    # setw is for displaying nicely
    print("Lower Triangular\t\tUpper Triangular")
 
    # Displaying the result :
    for i in range(n):
 
        # Lower
        for j in range(n):
            print(lower[i][j], end="\t")
        print("", end="\t")
 
        # Upper
        for j in range(n):
            print(upper[i][j], end="\t")
        print("")

import math
MAX = 100



def lu_Inverse(A, nrow):
    identity = []
    for i in range(nrow):
        row = [1 if (i == j) else 0 for j in range(nrow)]
        identity.append(row)

    return(luDecompositionD(luDecompositionD(A, identity, nrow)))


def Cholesky_Decomposition(matrix, n):
 
    lower = [[0 for x in range(n + 1)]
                for y in range(n + 1)]
 
    # Decomposing a matrix
    # into Lower Triangular
    for i in range(n):
        for j in range(i + 1):
            sum1 = 0
 
            # summation for diagonals
            if (j == i):
                for k in range(j):
                    sum1 += pow(lower[j][k], 2)
                lower[j][j] = int(math.sqrt(matrix[j][j] - sum1))
            else:
                 
                # Evaluating L(i, j)
                # using L(j, j)
                for k in range(j):
                    sum1 += (lower[i][k] *lower[j][k])
                if(lower[j][j] > 0):
                    lower[i][j] = int((matrix[i][j] - sum1) /
                                               lower[j][j])
 
    # Displaying Lower Triangular
    # and its Transpose
    print("Lower Triangular\t\tTranspose")
    for i in range(n):
         
        # Lower Triangular
        for j in range(n):
            print(lower[i][j], end = "\t")
        print("", end = "\t")
         
        # Transpose of
        # Lower Triangular
        for j in range(n):
            print(lower[j][i], end = "\t")
        print("")

def rowAdd(mtrx,R1,R2,fact=1):
    for i in range(mtrx.col_nos):
        mtrx[R1,i]+=fact*mtrx[R2,i]


def GaussJordan(mtrx):
    m=mtrx.row_nos   #number of rows
    n=mtrx.col_nos   #number of columns
    for i in range(m):
        pP=partialPivot(mtrx,i)
        for j in range(m):
            if j!=i:
                rowAdd(mtrx,j,i,-mtrx[j,i])

def inverse(mtrx):
    m=mtrx.row   #number of rows
    n=mtrx.col  #number of columns
    det_check=GaussJordan(mtrx)
    if det_check=="Unswappable zero pivot reached!":
        return('Determinant does not exist')
    else:
        C=[]
        for i in range(m):
            C+=[mtrx[i,m:]]
        return(Matrix(C))
    
'''# Define a matrix
matrix_data = [[ 2, 1], [7, 4]]
mtrx = Matrix(matrix_data)

# Find the inverse
inverse_matrix = inverse(mtrx)

Matrix.show(mtrx)
'''
