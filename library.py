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



def crank_nicolson(g: float,L: int,n: int, T: float,dt: float):
    """
    - g: g(x) function at t=0 that is g(x) = u(x,0)
    - L: Max value of position
    - n: number of spatial mesh points
    - T: Limit of time
    - dt: time step
    - The initial values a(t) and b(t) are given to be  0 for the case in the question.
    This code is specific for the case in the question.
    """
    dx = L / (n + 1)
    alpha = dt / (dx**2)  
    A = np.zeros((n, n))  
    B = np.zeros((n, n))  
    I = np.zeros((n, n))  

    '''
    The matrix A and B are created as per the Crank Nicolson method,
    the matrix A is a tridiagonal matrix with 2+2*alpha on the diagonal and -alpha on the off-diagonals
    The matrix B is a tridiagonal matrix with 2-2*alpha on the diagonal and alpha on the off-diagonals
    '''
    for i in range(n):
        A[i,i] = 2+2*alpha
        B[i,i] = 2-2*alpha
        for j in range(n):
            if j == i + 1 or j == i - 1:
                A[i,j] = -1*alpha
                B[i,j] = +1*alpha

    x = [0]
    for i in range(n - 1):
        x.append(x[i] + dx)
    '''
    The function g(x) is used to create the 
    initial values of the vector v0'''
    v0 = []
    for i in range(n):
        v0.append(g(x[i]))
    v0[-1] = v0[0]

    v0 = np.array(v0)
    v = v0.copy()
    '''Arrays are initialized to store the solution at each time step'''
    solution_at_each_time = [v0.copy()]
    for _ in range(int(T / dt)):
        C = np.matmul(np.linalg.inv(A), B)
        v = np.matmul(C, v)
        solution_at_each_time.append(v.copy())

    return solution_at_each_time, x