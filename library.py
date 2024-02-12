import numpy as np
import math  
import random  

def fixed_point(f, x0, tol):
    step = 1
    x1 = f(x0)
    while abs(x1 - x0) > tol:
        if step > 100:
            print("The roots are not converging")
            break
        else:
            x0 = x1
            x1 = f(x0)
            step += 1
    return x1, step





def midpoint(f,a,b,N):
 h=(b-a)/N
 val=0
 while a<=b:
  val+=h*f(a+h/2)
  a+=h
 return val

def trapezoidal(f,a,b,N):
 h=(b-a)/N
 val=0
 while a<=b:
  val+=h/2*(f(a)+f(a+h))
  a+=h
 return val

def simpsons(f,a,b,N):
 h=(b-a)/N
 val=0
 while a<=b:
  val+=h/3*(f(a)+4*f(a+h/2)+f(a+h))*0.5
  a+=h
 return val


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


def RK4(f,x0,y0,xf,h):
    X = []
    Y = []
    x=x0
    y=y0
    X.append(x)
    Y.append(y)
    while x<=xf:
        k1=h*f(x,y)
        k2=h*f(x+(h/2),y+(k1/2))
        k3=h*f(x+(h/2),y+(k2/2))
        k4=h*f(x+h,y+k3)
        #Upsaring x and y for the next iteration
        x = x + h
        y = y + 1 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        #storing each ouput in the arrays defined
        X.append(x)
        Y.append(y)
    return X, Y





def crank_nicholson(diff_coeff, init_condition, init_position, final_position, num_grid_points_x, num_grid_points_t, final_time):

    # Initialize grid points in x and t directions
    x_val = np.linspace(init_position, final_position, num_grid_points_x + 1)
    t_val = np.linspace(0, final_time, num_grid_points_t + 1)
    
    # Set init condition
    init_val = [init_condition(x) for x in x_val]
    init_val[0] = 0
    init_val[-1] = 0
    
    # Set up the coefficient matrix
    I2paB_inv_cols = []
    for j in range(num_grid_points_x + 1):
        X = np.zeros((num_grid_points_x + 1, 1))
        for step in range(150):
            flag = 1
            for i in range(num_grid_points_x + 1):
                sum_ = 0
                if i != 0:
                    sum_ += (- diff_coeff * X[i - 1][0])
                if i != num_grid_points_x:
                    sum_ += (- diff_coeff * X[i + 1][0])
                if i == j:
                    temp = (1 - sum_) / (2 + 2 * diff_coeff)
                else:
                    temp = (-sum_) / (2 + 2 * diff_coeff)
                if abs(temp - X[i][0]) > 1e-6:  # Tolerance is set to 1e-6
                    flag = 0
                X[i][0] = temp
            if flag == 1:
                break
        if flag == 0:
            print(f'Equation not solved after 150 steps for {j}th column')
            return None
        I2paB_inv_cols.append(X)
    
    I2paB_inv = np.concatenate(I2paB_inv_cols, axis=1)
    
    # Multiply (2I-alphaB) with I2paB_inv partially matrix free
    I2paB_inv_I2naB = []
    for row in range(num_grid_points_x + 1):
        I2paB_inv_I2naB.append([])
        for col in range(num_grid_points_x + 1):
            sum_ = I2paB_inv[row][col] * 2 * (1 - diff_coeff)
            if col != 0:
                sum_ += I2paB_inv[row][col - 1] * diff_coeff
            if col != num_grid_points_x:
                sum_ += I2paB_inv[row][col + 1] * diff_coeff
            I2paB_inv_I2naB[row].append(sum_)
    I2paB_inv_I2naB = np.array(I2paB_inv_I2naB)
    
    # Calculate the solution after each time step
    solution = [init_val]
    for _ in range(num_grid_points_t):
        solution.append(I2paB_inv_I2naB @ solution[-1])
        solution[-1][0] = 0
        solution[-1][-1] = 0
    
    # Return grid points and solution
    return x_val, t_val, np.array(solution)


def solve_poisson_equation(rho_function, init_x, final_x, init_y, final_y, u_init_y, u_final_y, u_init_x, u_final_x, grid_points):
    '''
    Solve the Poisson equation with given boundary conditions and grid points.

    Parameters:
        - rho_function: Function representing the source term rho(x, y)
        - init_x: Initial value of x
        - final_x: Final value of x
        - init_y: Initial value of y
        - final_y: Final value of y
        - u_init_y: Function representing u at y init
        - u_final_y: Function representing u at y final
        - u_init_x: Function representing u at x init
        - u_final_x: Function representing u at x final
        
    
    Returns:
        - x_values: Grid points in the x direction
        - y_values: Grid points in the y direction
        - solution: Solution to the Poisson equation
    '''
    # Define grid
    x_values = np.linspace(init_x, final_x, grid_points + 2)
    y_values = np.linspace(init_y, final_y, grid_points + 2)
    grid_spacing = (final_x - init_x) / (grid_points + 1)
    
    # Check if the grid is square
    if (final_y - init_y) / (grid_points + 1) != grid_spacing:
        raise ValueError("The grid is not square")
    
    A = np.zeros((grid_points**2, grid_points**2))
    
    # Populate matrix A
    for i in range(grid_points**2):
        A[i, i] = 4
        if i == 0:
            A[i, i + 1] = -1
            A[i, i + grid_points] = -1
        elif i < grid_points:
            A[i, i - 1] = -1
            A[i, i + 1] = -1
            A[i, i + grid_points] = -1
        elif i < (grid_points**2 - grid_points):
            A[i, i - 1] = -1
            A[i, i + 1] = -1
            A[i, i - grid_points] = -1
            A[i, i + grid_points] = -1
        elif i < (grid_points**2 - 1):
            A[i, i - 1] = -1
            A[i, i + 1] = -1
            A[i, i - grid_points] = -1
        else:
            A[i, i - 1] = -1
            A[i, i - grid_points] = -1
    
    # Populate matrix B
    B = []
    for i in range(1, grid_points + 1):
        for j in range(1, grid_points + 1):
            summation = rho_function(x_values[i], y_values[j]) * grid_spacing**2
            if i == 0:
                summation += u_init_x(y_values[j])
            if i == grid_points:
                summation += u_final_x(y_values[j])
            if j == 0:
                summation += u_init_y(x_values[i])
            if j == grid_points:
                summation += u_final_y(x_values[i])
            B.append(summation)
    B = np.array(B)[:, None]
    
    # Solve for u
    u = np.linalg.solve(A, B)
    u = np.array(u).reshape((grid_points, grid_points))
    u = np.append(u_init_y(y_values[1:-1, None]), u, axis=1)
    u = np.append(u, u_final_y(y_values[1:-1, None]), axis=1)
    u = np.append([u_init_x(x_values)], u, axis=0)
    u = np.append(u, [u_final_x(x_values)], axis=0)
    
    return x_values, y_values, u
