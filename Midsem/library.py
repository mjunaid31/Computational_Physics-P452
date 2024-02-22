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









def lu_dec(A):
    
    n = len(A) 
    if n != len(A[0]): 
        print('Not square!')
        return None

    for j in range(n):
        for i in range(1,n):
            if i <= j:
                sum = 0
                for k in range(0,i):
                    sum += (A[i][k] * A[k][j])
                A[i][j] = A[i][j] - sum
            else:
                sum = 0
                for k in range(0,j):
                    sum += (A[i][k] * A[k][j])
                A[i][j] = (A[i][j] - sum) / A[j][j]
    return A


def for_back_LU(A,B):
    Y = []
    n = len(B)
    for i in range(n):
        s = 0
        for j in range(i):
            s += (A[i][j] * Y[j])
        Y.append(B[i][0]-s)
    
    X = Y[:]
    for i in range(n-1,-1,-1):
        s = 0
        for j in range(i + 1, n):
            s+= (A[i][j] * X[j])
        X[i] = (Y[i] - s) / A[i][i]

    for i in range(n):
        X[i] = [X[i]]

    return X



def eqn_solve_lu(A,B):
    L=lu_dec(A)
    L1=for_back_LU(L,B)
    return L1



def bracketcheck(a,b,f):
    if f(a)*f(b)<0:
        return True
    else:
        return False    


def bracket(a,b,f):
    n=0
    while f(a)*f(b)>=0:
        if abs(f(a))>abs(f(b)):
            b=b+0.5*(b-a)
        else:
            a=a-0.5*(b-a)       
    return(a,b)

def bisection(a,b,f,T):    
    epsilon=T
    delta=0.001
    count=0
    while (abs(b-a))>epsilon:
        c=(a+b)/2
        if f(a)*f(c)>0:
            a=c
        else:
            b = c 
        count+=1       
    return c,count 


def bisection2(a,b,f,T):
    #a0,b0=bracket(a0,b0,f)
    epsilon=T
    delta=0.001
    count=0
    initlist=[]
    while (abs(b-a))>epsilon:
        c=(a+b)/2
        if f(a)*f(c)>0:
            a=c
        else:
            b = c 
        count+=1
        initlist.append((c,count))       
    return initlist 



#Roots of non linear equation-Newton raphson
def newtonraphson(x0,f,fd,T):
    count=0
    xn=x0
    xn1=xn-(f(xn)/fd(xn))
    while True: 
        xn=xn1
        xn1=xn-(f(xn)/fd(xn)) 
        count+=1
        if abs(xn1-xn)<T:
            break          
    return xn1,count+1  



#Roots of non linear equation-Regula falsi
def regulafalsi(a,b,f,T):
    epsilon=T
    
    for i in range(0,1):
        c=b-(((b-a)*f(b))/(f(b)-f(a)))
        v=c  
        if f(a)*f(c)<0:
            b=c       
        else:    
            a=c 

     
    count=1

    while True:
        v=c
        c=b-(((b-a)*f(b))/(f(b)-f(a)))
        if f(a)*f(c)<0:
            b=c       
        else:    
           a=c 
        if abs(v-c)<epsilon:
            break 
        count+=1
    return c,count

def regulafalsi2(a,b,f,T):
    epsilon=T    
    inlist=[]
    for i in range(0,1):
        c=b-(((b-a)*f(b))/(f(b)-f(a)))
        v=c  
        if f(a)*f(c)<0:
            b=c       
        else:    
            a=c 

     
    count=1
    inlist.append((c,count))
    while True:
        v=c
        c=b-(((b-a)*f(b))/(f(b)-f(a)))
        if f(a)*f(c)<0:
            b=c       
        else:    
           a=c 
        if abs(v-c)<epsilon:
            break 
        count+=1
        inlist.append((c,count))
    return inlist

def pde_explicit_solve(g: callable,a: callable, b: callable, x0: float, x_m: float, t0: float, t_m: float, N_x: int, N_t: int,req_time_step: int,iflist=True):
    '''
    # Explicit Finite Difference Method
    for solving the heat equation
    ## Parameters
    - g: Initial condition function u(x,t=0) = g(x)
    - a: Boundary condition function u(x=0,t) = a(t)
    - b: Boundary condition function u(x=x_m,t) = b(t)
    - x0: Initial value of x
    - x_m: Final value of x
    - t0: Initial value of t
    - t_m: Final value of t
    - N_x: Number of steps to divide the interval [x0,x_m]
    - N_t: Number of steps to divide the interval [t0,t_m]
    - req_time_step: The time step to which the solution is to be calculated
    - iflist: If True, the function will return the list of u values, if False, the function will return u as a column matrix or a vector
    ## Returns
    - x: List of x values
    - t: List of t values
    - u: List of List of u values or vector depending on the value of iflist
    '''
    hx = (x_m - x0) / N_x
    ht = (t_m - t0) / N_t
    x=[x0 + i*hx for i in range(1,N_x)]
    alpha = ht / (hx**2)

    if alpha > 0.5:
        raise ValueError("The value of alpha should be less than 0.5")
    u = [[g(i)] for i in x]
    A=[[0 for i in range(N_x-1)] for j in range(N_x-1)]

    for i in range(len(A)):
        for j in range(len(A[i])):
            if i==j:
                A[i][j]=1+2*alpha
            elif abs(i-j)==1:
                A[i][j]=-alpha

    A1 = Get_Gauss_jordan_inv(A)
    del A
    An = np.linalg.matrix_power(A1,req_time_step)   
    del A1
    v_req = np.matmul(An,u).tolist()
    del An
    v_req.insert(0,[a(t0)])
    v_req.append([b(t0)])
    x.insert(0,x0)
    x.append(x_m)
    ulist=[]
    if iflist==False:
        return x,v_req,[t0 + i*ht for i in range(N_t+1)]
    else:
        for i in range(len(v_req)):
            ulist.append(v_req[i][0])        
        return x,ulist,[t0 + i*ht for i in range(req_time_step+1)]
    


def Get_Gauss_jordan_inv(A):
    '''
    # Inverse of a Matrix using Gauss Jordan Method
    ## Parameters
    - A: The matrix whose inverse is to be found
    ## Returns
    - The inverse of the matrix A
    '''

    if len(A) != len(A[0]):
        raise ValueError('Matrix is not square')

    n = len(A)
    I = []
    for row in range(n):
        I.append(list())
        for col in range(n):
            if col == row:
                I[row].append(1)
            else:
                I[row].append(0)
    for curr in range(n): 
        if A[curr][curr] == 0:
            max_row = curr
            for row in range(curr + 1,n):
                if abs(A[row][curr]) > abs(A[max_row][curr]):
                    max_row = row
            if max_row == curr:
                return None
            A[curr],A[max_row] = A[max_row], A[curr]
            I[curr],I[max_row] = I[max_row], I[curr]
        if A[curr][curr] != 1:
            pivot = A[curr][curr]
            for i in range(n):
                A[curr][i] = A[curr][i] / pivot
                I[curr][i] = I[curr][i] / pivot
        for i in range(0,n):
            if i == curr:
                continue
            if A[i][curr] != 0:
                lead = A[i][curr]
                for j in range(0,n):
                    A[i][j] = A[i][j] - (A[curr][j] * lead)
                    I[i][j] = I[i][j] - (I[curr][j] * lead)
    return I



    
