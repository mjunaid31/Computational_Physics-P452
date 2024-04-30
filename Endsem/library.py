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
def newton_raphson(func: callable, deriv_func: callable, initial_guess: float, tolerance: float):
    '''
    Newton-Raphson Method for Finding a Single Variable Root
    
    Parameters:
    - func: Function to find the root of
    - deriv_func: Derivative of the function func
    - initial_guess: Initial guess for the root
    - tolerance: Tolerance level for convergence
    
    Returns:
    - root: The root of the function
    - iterations: Number of iterations required to reach the tolerance
    - root_history: List containing the progression of root estimates during iterations
    '''
    iterations = 0
    current_root = initial_guess
    next_root = current_root - (func(current_root) / deriv_func(current_root))
    root_history = [next_root]
    
    while True:
        current_root = next_root
        next_root = current_root - (func(current_root) / deriv_func(current_root)) 
        iterations += 1
        if abs(next_root - current_root) < tolerance:
            break
        root_history.append(next_root)
          
    return next_root, iterations, root_history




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



def regula_falsi_new(a: float, b: float, func: callable, tolerance: float):
    '''
    Regula Falsi Method for Finding a Root of a Function
    
    Parameters:
    - a: Initial lower bound of the bracketing interval
    - b: Initial upper bound of the bracketing interval
    - func: Function to find the root of
    - tolerance: Tolerance level for convergence
    
    Returns:
    - root: The root of the function
    - iterations: Number of iterations required to reach the tolerance
    '''
    epsilon = tolerance
    # Bracketing interval initialization
    # a, b = bracket(a, b, func)
    
    # Initial approximation of the root using linear interpolation
    for _ in range(1):
        c = b - (((b - a) * func(b)) / (func(b) - func(a)))
        c_old = c  
        if func(a) * func(c) < 0:
            b = c       
        else:    
            a = c 
    
    count = 1
    while True:
        c_old = c
        c = b - (((b - a) * func(b)) / (func(b) - func(a)))
        if func(a) * func(c) < 0:
            b = c       
        else:    
            a = c 
        # Check for convergence
        if abs(c_old - c) < epsilon:
            break 
        count += 1
    
    return c, count



def regula_falsi_new2(initial_lower_bound: float, initial_upper_bound: float, func: callable, tolerance: float):
   
    epsilon = tolerance
    # Bracketing interval initialization
    # initial_lower_bound, initial_upper_bound = bracket(initial_lower_bound, initial_upper_bound, func)
    
    # Initial approximation of the root using linear interpolation
    intermediate_list = []
    for _ in range(1):
        c = initial_upper_bound - (((initial_upper_bound - initial_lower_bound) * func(initial_upper_bound)) / (func(initial_upper_bound) - func(initial_lower_bound)))
        c_old = c  
        if func(initial_lower_bound) * func(c) < 0:
            initial_upper_bound = c       
        else:    
            initial_lower_bound = c 

    count = 1
    intermediate_list.append(c)
    while True:
        c_old = c
        c = initial_upper_bound - (((initial_upper_bound - initial_lower_bound) * func(initial_upper_bound)) / (func(initial_upper_bound) - func(initial_lower_bound)))
        if func(initial_lower_bound) * func(c) < 0:
            initial_upper_bound = c       
        else:    
           initial_lower_bound = c 
        if abs(c_old - c) < epsilon:
            break 
        count += 1
        intermediate_list.append(c)
    return intermediate_list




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



def coupledRK4(fns,xin,yins,limit,h):
    limit -= h/2 
    n = len(yins) 
    k1 = [0 for i in range(n)]
    k2 = [0 for i in range(n)]
    k3 = [0 for i in range(n)]
    k4 = [0 for i in range(n)]
    tys= [0 for i in range(n)] 
    datY = []
    for i in range(n):
        datY.append([yins[i]])
    datT = [xin]
    while xin < limit:
        for i in range(n):
            k1[i] = h*fns[i](yins,xin)    
        for i in range(n):
            tys[i] = yins[i] + (k1[i] / 2)
        for i in range(n):
            k2[i] = h*fns[i](tys, (xin + (h/2)))
        for i in range(n):
            tys[i] = yins[i] + (k2[i] / 2)
        for i in range(n):
            k3[i] = h*fns[i](tys, (xin + (h/2)))   
        for i in range(n):
            tys[i] = yins[i] + k3[i]
        for i in range(n):
            k4[i] = h*fns[i](tys, (xin + h))
        for i in range(n):
            yins[i] += ((k1[i] + (2 * k2[i]) + (2 * k3[i]) + (k4[i])) / 6)
        xin += h
        for i in range(n):
            datY[i].append(yins[i])
        datT.append(xin)
    return datT, datY

def laguerreinterpol(xlist,ylist,x):
    s=0
    for i in range(0,len(xlist)):
        p=1
        for k in range(0,len(xlist)):
            if i==k:
                p=p
            else:    
               p=p*(((x-xlist[k])/(xlist[i]-xlist[k])))
        p=p*ylist[i]       
        s=s+p
    return s



def shootingRK4(fns,x0,y0,x1,y1,guess1,tol,h):    
    X,Y = coupledRK4(fns,x0,[y0,guess1],x1,h)
    ye1 = Y[0][-1]
    if abs(ye1 - y1) < tol:
        return X,Y
    if ye1 < y1:
        guess1side = -1
    else :
        guess1side = 1
    guess2 = guess1 + 2   
    X,Y =coupledRK4(fns,x0,[y0,guess2],x1,h)
    ye2 = Y[0][-1]
    if ye2 < y1:
        guess2side = -1
    else :
        guess2side = 1
    while guess1side * guess2side != -1:

        if abs(y1-ye2) > abs(y1-ye1):
            guess2 = guess1 - abs(guess2-guess1)
        else:
            guess2 += abs(guess2-guess1)
        X,Y = coupledRK4(fns,x0,[y0,guess2],x1,h)
        ye2 = Y[0][-1]
        if ye2 < y1:
            guess2side = -1
        else :
            guess2side = 1
    i = 0
    while True:
        newguess = guess1 + (((guess2 - guess1)/(ye1 - ye2))*(y1 - ye2))
        i += 1
        X,Y = coupledRK4(fns,x0,[y0,newguess],x1,h)
        yvalnew = Y[0][-1]
        if abs(yvalnew - y1) <tol:
            break
        if yvalnew < y1:
            guess1 = newguess
            ye1 = yvalnew
        else:
            guess2 = newguess
            ye2 = yvalnew
    return X,Y

def pdeexplicitmethod(f,nx,nt,lx,lt,N):
    hx=lx/nx
    ht=lt/nt
    a = ht/(pow(hx,2))
    V0,V1 = [0],[0]
    for i in range(nx+1):
        V1.append(0)
    for i in range(nx+1):
        V0.append(f(i*hx))
    for j in range(N):
        for i in range(nx+1):
            if i==0:
                V1[i]=(1-2*a)*V0[i] + (a*V0[i+1])
            elif i==nx:
                V1[i]=(a*V0[i-1]) + (1-2*a)*V0[i]
            else:
                V1[i]=(a*V0[i-1]) + (1-2*a)*V0[i] + (a*V0[i+1])
        for i in range(nx+1):
            V0[i] = V1[i]        
    if N==0:
        return V0
    else:
        return V1

    
def eigenvalue(A,x0,tol):
    ev0=mat_mul(A,x0)
    den=(dot_prod(mat_mul(A,x0),x0))[0][0]
    ev1=mat_mul(A,ev0)
    num=dot_prod(ev1,x0)[0][0]
    l=num/den
    den=num
    ev0=ev1
    ev1=mat_mul(A,ev0)
    num=dot_prod(ev1,x0)[0][0]
    l1=num/den
    den=num
    ev0=ev1    
    i=2
    while abs(l1-l)>tol: 
        l=l1 
        ev1=mat_mul(A,ev0)
        num=dot_prod(ev1,x0)[0][0]
        l1=num/den
        den=num
        i+=1
        ev0=ev1
    sum=0
    for k in range(len(ev1)):
        sum+=ev1[k][0]**2
    for j in range(len(ev1)):
        ev1[j][0]=ev1[j][0]/(sum**(0.5))
    return l1,ev1,i

def mat_mul(A,B):
    result=[[0 for i in range(len(B[0]))] for i in range(len(A))]
    for i in range(len(A)):
        for j in range(len(B[0])):
            for k in range(len(B)):
                result[i][j] += A[i][k] * B[k][j]
    return result            


def dot_prod(A,B):
    U=get_transpose(A)
    P=mat_mul(U,B)
    return P


def get_transpose(matrix):
    rows = len(matrix)
    columns = len(matrix[0])
    matrix_T = []
    for j in range(columns):
        row = []
        for i in range(rows):
           row.append(matrix[i][j])
        matrix_T.append(row)
    return matrix_T

def Cholesky_decompose(A):

    if symmcheck(A) == False:
        raise ValueError('The matrix is not symmetric')
      
    from math import sqrt
    if len(A) != len(A[0]):
        return None
    n = len(A)

    for row in range(n):
        for col in range(row,n): 
            if row == col:
                sum = 0
                for i in range(row):
                    sum += (A[row][i] ** 2)
                A[row][row] = sqrt(A[row][row] - sum)
            else:
                sum = 0
                for i in range(row):
                    sum += (A[row][i] * A[i][col])
                A[row][col] = (A[row][col] - sum) / A[row][row]
                A[col][row] = A[row][col]   
    for row in range(n):
        for col in range(row + 1,n):
            A[row][col] = 0   
    return A

def sup_chol_dec(A):
    L=Cholesky_decompose(A)
    LT=get_transpose(np.copy(L).tolist())
    LP=[[0 for i in range(len(L))] for i in range(len(L))]
    for i in range(len(L)):
        for j in range(len(L)):
            LP[i][j]=L[i][j]+LT[i][j]
    for i in range(len(L)):
        LP[i][i]=LP[i][i]/2
    return LP    

def Cholesky_dec(A,B):
    '''
    # Solving using Cholesky Decomposition
        Solves the Equation A.X = B
    ## Parameters
    - A: The matrix A in the equation A.X = B
    - B: The matrix B in the equation A.X = B
    ## Returns
    - X: The solution of the equation A.X = B
    '''
    LP=sup_chol_dec(np.copy(A))
    del A
    A=LP
    Y = []
    n = len(B)
    for i in range(n):
        sum = 0
        for j in range(i):
            sum += (A[i][j] * Y[j])
        Y.append((B[i][0]-sum)/A[i][i])

    X = Y
    for i in range(n-1,-1,-1):
        sum = 0
        for j in range(i + 1, n):
            sum += (A[i][j] * X[j])
        X[i] = (Y[i] - sum) / A[i][i]

    for i in range(n):
        X[i] = [X[i]]

    return Y


def symmcheck(A):
    '''
    # Checks if a matrix is symmetric
    ## Parameters
    - A: The matrix to be checked
    ## Returns
    - True if the matrix is symmetric, False otherwise
    '''
    for i in range(len(A)):
        for j in range(len(A[i])):
            if i != j:
                if A[i][j] != A[j][i]:
                    return False
    return True

def gauss_seidel_fn(A,B,tolerance):

    '''
    # Gauss Seidel Method
    Solves the Linear Equation A.X = B using Gauss Seidel Method
    It does not check for the Diagonal Dominance of the matrix A
    The limit of the Steps is 200, if the solution is not found in 200 steps, it returns an error message
    '''
    n = len(A)
    X = list([0] for i in range(n))
    for steps in range(200):
        flag = 1
        for i in range(n):
            sum = 0
            for j in range(i):
               sum += (A[i][j] * X[j][0])
            for j in range(i+1,n):
                sum += (A[i][j] * X[j][0])
            temp = (B[i][0] - sum) / (A[i][i])
            if (abs(temp) - abs(X[i][0])) > tolerance:
               flag = 0
            X[i][0] = temp
        if flag == 1:
            return X,steps + 1
    print('Eqn not solved after 200 steps')
    return None,200


def Check_diagonal_dominance(m) :
    n=len(m)
    for i in range(0, n) :        
        sum = 0
        for j in range(0, n) :
            sum = sum + abs(m[i][j])    
        sum = sum - abs(m[i][i])
        if (abs(m[i][i]) < sum) :
            return False 
    return True

def Gauss_seidel(A,B,T):
    '''
    # Gauss Seidel Method
    This function solves the Linear Equation A.X = B using Gauss Seidel Method
    Also Checks for Diagonal Dominance of the matrix A. If the matrix is not diagonally dominant, it returns an error message
    '''
    if Check_diagonal_dominance(A)==True:
        return gauss_seidel_fn(A,B,T)
    else:
        raise ValueError('The matrix is not diagonally dominant')   
    
def Get_gauss_seidel_inv(A, tolerance):
    '''
    # Inverse Using Gauss Seidel Method
    '''
    if len(A) != len(A[0]):
        raise ValueError('The matrix is not square')
    
    A_inv_cols = []
    
    for i in range(len(A)):
        I_col = np.zeros((len(A),1)).tolist()
        I_col[i][0] = 1
        A_inv_col, _ = Gauss_seidel(A,I_col, tolerance)
        A_inv_cols.append(A_inv_col)
    A_inv = np.array(A_inv_cols[0])
    for i in range(1,len(A)):
        A_inv = np.append(A_inv,A_inv_cols[i],axis = 1) 
    return A_inv


def LU_decompose(A):
    '''
    # LU Decomposition of a Matrix
    '''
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
    '''
    # Forward and Backward Substitution for LU Decomposition
    '''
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



def make_diag_non_0(A,B):
    '''
    # Making the Diagonal Elements Non-Zero for LU Decomposition
    ## Parameters
    - A: The matrix A in the equation A.X = B
    - B: The matrix B in the equation A.X = B
    ## Returns
    - A: The matrix A with diagonal elements non-zero
    - B: The Corresponding matrix B
    '''
    flag = 0
    for i in range(len(A)):
        if A[i][i] == 0:
            flag = 1
            if i<len(A)-1:
                A[i],A[i+1] = A[i+1],A[i]
                B[i],B[i+1] = B[i+1],B[i]
            else:
                A[i],A[0] = A[0],A[i]
                B[i],B[0] = B[0],B[i]  
            return make_diag_non_0(A,B)      
    if flag == 0:
        return A,B



def LU_dec(A,B):
    '''
    # LU Decomposition Method for solving the equation A.X = B
    '''
    # A,B = make_diag_non_0(A,B)
    A,B = Make_diag_dominant(A,B)
    L=LU_decompose(A)
    L1=for_back_LU(L,B)
    return L1




def gauss_jordan(A,B):
    '''
    # Gauss Jordan Method
    ## Parameters
    - A: The matrix A in the equation A.X = B
    - B: The matrix B in the equation A.X = B
    ## Returns
    - Solution: X,The solution of the equation A.X = B
    '''
    augmat = A #constructing augmented matrix
    for row in range(len(augmat)):
        augmat[row].append(B[row][0])
    for curr in range(len(augmat)): #curr takes the index of each column we are processing
        if augmat[curr][curr] == 0: #row swap if zero
            max_row = curr
            for row in range(curr + 1,len(augmat)):
                if abs(augmat[row][curr]) > abs(augmat[max_row][curr]):
                    max_row = row
            if max_row == curr: #if max elemnt is still zero, max_row is not changed; no unique solution
                return None
            augmat[curr],augmat[max_row] = augmat[max_row], augmat[curr]
        #making the pivot element 1
        if augmat[curr][curr] != 1:
            pivot_term = augmat[curr][curr]
            for i in range(len(augmat[curr])):
                augmat[curr][i] = augmat[curr][i] / pivot_term
        #making others zero
        for i in range(0,len(augmat)):
            if i == curr: #skipping the pivot point
                continue
            if augmat[i][curr] != 0:
                lead_term = augmat[i][curr]
                for j in range(curr,len(augmat[i])): #elements before the curr column are zero in curr row, so no need to calculate
                    augmat[i][j] = augmat[i][j] - (augmat[curr][j] * lead_term)
    solution = []
    for i in range(len(augmat)):
        solution.append([augmat[i][-1]]) #Taking last elements into a list to form column matrix
    return solution


def Make_diag_dominant(A,B):
    '''
    # Making the matrix A Diagonally Dominant
    Returns the Diaonally Dominant matrix A and the corresponding B
    '''
    n = len(A)
    for i in range(n):
        sum=0
        for j in range(n):
            if j != i:
                sum += abs(A[i][j])
        if abs(A[i][i])>sum:
            continue
        else:
            c = i + 1
            flag = 0
            while c<n:
                sum = 0
                for j in range(n):
                    if j != i:
                        sum += abs(A[c][j])
                if abs(A[c][i])>sum:
                    flag = 1
                    break
                else:
                    c+=1
            if flag==0:
                return None,None
            else:
                A[i],A[c]=A[c],A[i]
                B[i],B[c]=B[c],B[i]
    return A,B




def conjugate_gradient1(A: list,B: list,guess: list,T: float):
    '''
    # Cojugate Gradient Method
    Solves the Linear Equation A.X = B using Conjugate Gradient Method
    ## Parameters
    - A: The matrix A in the equation A.X = B. *A must be a symmetric and positive definite matrix*
    - B: The matrix B in the equation A.X = B
    - guess: The initial guess for the solution
    - T: Tolerance
    ## Returns
    - X: The solution of the equation A.X = B
    - i: Number of iterations required to reach the tolerance
    '''
    x0=guess
    r0 = np.add(B, -1 * np.matmul(A, x0))
    d0 = np.copy(r0)
    i=1
    while True:
        alpha1 = np.matmul(np.transpose(r0), r0) / np.matmul(np.transpose(d0), np.matmul(A, d0))
        x1 = np.add(x0, alpha1[0][0]*d0)
        r1 = np.add(r0, -1 * alpha1[0][0] * np.matmul(A, d0))
        if np.linalg.norm(r1) < T and i<=len(A):
            return x1.tolist(),i
        
        elif i>len(A):
            print("Maybe the matrix A dosent satisfy the conditions for the Conjugate Gradient Method")
            return None
        else: 
            beta1 = np.matmul(np.transpose(r1), r1) / np.matmul(np.transpose(r0), r0)
            d1 = np.add(r1, beta1[0][0] * d0)
            x0 = x1
            del x1
            r0 = r1
            del r1
            d0 = d1
            del d1
            i+=1


def fn_list_matmul(A_ij, B):
    rows_A = len(B)
    cols_A = len(B[0])

    result = []
    for i in range(rows_A):
        row = []
        for j in range(cols_A):
            element = sum(A_ij(i, k) * B[k][j] for k in range(len(B)))
            row.append(element)
        result.append(row)

    return result


def conjugate_gradient2(A: callable,B: list,guess: list,T: float,n: int):
    x0=guess
    r0 = np.add(B, -1 * np.array(fn_list_matmul(A, x0)))
    d0 = np.copy(r0)
    i=1
    reslist = [np.linalg.norm(r0)]
    while True:
        alpha1 = np.matmul(np.transpose(r0), r0) / np.matmul(np.transpose(d0), np.array(fn_list_matmul(A, d0)))
        x1 = np.add(x0, alpha1[0][0]*d0)
        r1 = np.add(r0, -1 * alpha1[0][0] * np.array(fn_list_matmul(A, d0)))
        reslist.append(np.linalg.norm(r1))
        if np.linalg.norm(r1) < T and i<=n:
            return x1.tolist(),reslist,i
        elif i>n:
            print("Maybe the matrix A dosent satisfy the conditions for the Conjugate Gradient Method")
            return None
        else: 
            beta1 = np.matmul(np.transpose(r1), r1) / np.matmul(np.transpose(r0), r0)
            d1 = np.add(r1, beta1[0][0] * d0)
            x0 = x1
            del x1
            r0 = r1
            del r1
            d0 = d1
            del d1
            i+=1


def read_mat(filename: str,delimiter: str = '\t'):
    '''
    Reading matrices from a file

    # Parameters
    - filename: The name of the file from which the matrices are to be read
    # Returns
    - The list of matrices read from the file seperated from "#"
    '''
    matrices = []
    current_matrix = []

    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()  
            if not line or line.startswith("#"):
                if current_matrix: 
                    matrices.append(current_matrix)
                    current_matrix = []  
                continue
            
            try:
                row = [float(num) for num in line.split(delimiter)]
                current_matrix.append(row)
            except ValueError:
                # print("Skipping non-numeric line:", line)
                pass
        if current_matrix:
            matrices.append(current_matrix)
    return matrices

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


def poisson_equation(rho_function, init_x, final_x, init_y, final_y, u_init_y, u_final_y, u_init_x, u_final_x, grid_points):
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
        - x_val: Grid points in the x direction
        - y_val: Grid points in the y direction
        - solution: Solution to the Poisson equation
    '''
    # Define grid
    x_val = np.linspace(init_x, final_x, grid_points + 2)
    y_val = np.linspace(init_y, final_y, grid_points + 2)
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
            summation = rho_function(x_val[i], y_val[j]) * grid_spacing**2
            if i == 0:
                summation += u_init_x(y_val[j])
            if i == grid_points:
                summation += u_final_x(y_val[j])
            if j == 0:
                summation += u_init_y(x_val[i])
            if j == grid_points:
                summation += u_final_y(x_val[i])
            B.append(summation)
    B = np.array(B)[:, None]
    
    # Solve for u
    u = np.linalg.solve(A, B)
    u = np.array(u).reshape((grid_points, grid_points))
    u = np.append(u_init_y(y_val[1:-1, None]), u, axis=1)
    u = np.append(u, u_final_y(y_val[1:-1, None]), axis=1)
    u = np.append([u_init_x(x_val)], u, axis=0)
    u = np.append(u, [u_final_x(x_val)], axis=0)
    
    return x_val, y_val, u


def power_method(A :list,x0: list,tol = 1e-6):
    '''
    # Power Method
    This function finds the largest eigenvalue and the corresponding eigenvector

    ## Condition
    - n x n matrix A has n linearly independent eigenvectors
    - Eigenvalues can be ordered in magnitude : |λ1| > |λ2| > · · · > |λn|. The λ1 is called the dominant eigenvalue and the corresponding eigenvector is the dominant eigenvector of A.

    ## Paremeters
    - A: The matrix for which the eigenvalues and eigenvectors are to be found
    - x0: The initial guess for the eigenvector
    - tol: The tolerance for the solution
    ## Returns
    - eigval: The largest eigenvalue
    - eigvec: The corresponding eigenvector
    '''
    A=np.array(A)
    x0=np.array(x0)
    x_copy = np.copy(x0)
    lam_0 = np.matmul(np.matmul(np.linalg.matrix_power(A,2),x0).T,np.matmul(np.linalg.matrix_power(A,1),x0))/np.matmul(np.matmul(np.linalg.matrix_power(A,1),x0).T,np.matmul(np.linalg.matrix_power(A,1),x0))
    lam_1 = np.matmul(np.matmul(np.linalg.matrix_power(A,3),x0).T,np.matmul(np.linalg.matrix_power(A,2),x0))/np.matmul(np.matmul(np.linalg.matrix_power(A,2),x0).T,np.matmul(np.linalg.matrix_power(A,2),x0))
    i=3
    while abs(lam_1-lam_0)>tol:
        lam_0 = lam_1
        lam_1 = np.matmul(np.matmul(np.linalg.matrix_power(A,i+1),x0).T,np.matmul(np.linalg.matrix_power(A,i),x0))/np.matmul(np.matmul(np.linalg.matrix_power(A,i),x0).T,np.matmul(np.linalg.matrix_power(A,i),x0))
        i+=1

    eigval = lam_1
    eigvec = np.matmul(np.linalg.matrix_power(A,i-1),x_copy)
    norm = np.linalg.norm(eigvec)
    eigvec = eigvec/norm
    return eigval,eigvec,i  



def QR_factorize(A):
    A = np.array(A) if type(A) != np.ndarray else A
    Q = np.zeros(A.shape)
    R = np.zeros(A.shape)
    for i in range(A.shape[1]):
        u_i = A[:,i]
        sum = 0
        for j in range(i):
            sum += np.dot(A[:,i],Q[:,j])*Q[:,j]
        u_i = u_i - sum
        Q[:,i] = u_i/np.linalg.norm(u_i)
        for j in range(i+1):
            R[j,i] = np.dot(A[:,i],Q[:,j])
            
    return Q,R

def QR_fact_sol(A,tolerance = 1e-6):
    A = np.array(A)
    copy_A = np.copy(A)
    Q,R = QR_factorize(A)
    A = np.matmul(R,Q)
    i=1
    while np.linalg.norm(A-copy_A)>tolerance:
        copy_A = np.copy(A)
        Q,R = QR_factorize(A)
        A = np.matmul(R,Q)
        i+=1
    return np.diag(A),i



def polynomial_fit(xlist: list,ylist: list,sigma_list: list,degree: int,tol=1e-6):
    '''
    # Polynomial Fitting
    This function finds the best fit polynomial for a given set of data points
    Finds the fit for the equation y = a0 + a1*x + a2*x^2 + ... + an*x^n
    ## Parameters
    - xlist: The x-coordinates of the data points
    - ylist: The y-coordinates of the data points
    - sigma_list: The error in the y-coordinates of the data points
    - degree: The degree of the polynomial to be fit
    ## Returns
    - a: The coefficients of the best fit polynomial
    '''
    xlist = np.array(xlist)
    ylist = np.array(ylist)
    sigma_list = np.array(sigma_list)
    A_matrix = np.zeros((degree+1,degree+1))

    for i in range(degree+1):
        for j in range(degree+1):
            A_matrix[i][j] = np.sum((xlist**(i+j))/(sigma_list**2))
    B_matrix = np.zeros(degree+1)
    for i in range(degree+1):
        B_matrix[i] = np.sum((ylist*(xlist**i))/(sigma_list**2))
    # a = Gauss_seidel_solve(A_matrix.tolist(),B_matrix.tolist(),T=tol)
    a = np.linalg.solve(A_matrix,B_matrix)    
    return a,A_matrix



class ran_no_gen():
    def __init__(self,seed, a = 1103515245, c = 12345 ,m = 32768):
        # initiation of data input
        self.term = seed
        self.a = a
        self.c = c
        self.m = m
    def gen(self):
        # generates a random number
        self.term = (((self.a * self.term) + self.c) % self.m)
        return self.term/self.m
    def genlist(self,length):
        # returns a list of 'n' random numbers in the range (0,1) where 'n' is 'length'.
        RNs = []
        for i in range(length):
            self.term = (((self.a * self.term) + self.c) % self.m)
            RNs.append(self.term / self.m)
        return RNs 
    
def int_monte_carlo(f: float,a: float,b: float,N: int,seed: int,multiplier=1103515245,m=32768,c=12345):
    '''
    # Monte Carlo Integration
    ## Parameters
    - f: Function to be integrated
    - a: Lower limit of the integral
    - b: Upper limit of the integral
    - N: Number of random numbers to be generated
    - seed: Seed for the random number generator
    ## Returns
    - F: The value of the integral
    '''
    p=ran_no_gen(seed,m=m,c=c,a=multiplier)
    F=0
    for i in range(N):
        k=p.gen()
        k=((b-a)*(k))+a
        F+=((b-a)*f(k))/N   
    return F 


def chi_square_Linear_reg(x, y, sigma):
    #here sigma is the error in y
    a=0.0
    b=0.0
    chisquare=0.0
    n=len(y)
    m=len(x)
    S=0.0
    Sx=0.0
    Sy=0.0
    Sxx=0.0
    Sxy=0.0
    global covariance_ab
    global erroraglobal
    global error_b
    y_p=[0 for x in range(n)]
    for i in range(m):
        y_p[i]=a * b*x[i]
        chisquare=chisquare+((y[i]-y_p[i])/sigma[i])**2
        S+=1/sigma[i]**2
        Sx+=x[i]/sigma[i]**2
        Sy+=y[i]/sigma[i]**2
        Sxx+=(x[i]/sigma[i])**2
        Sxy+=x[i]*y[i]/sigma[i]**2
    delta=S*Sxx-(Sx)**2
    a=(Sxx*Sy-Sx*Sxy)/delta
    b=(S*Sxy-Sx*Sy)/delta
    covariance_ab=-Sx/delta
    error_a=np.sqrt(Sxx/delta)
    error_b=np.sqrt(S/delta)
    return a,b,covariance_ab,error_a,error_b

import numpy as np

def var_Monte_carlo(energy_function, probability_function, initial_r, r_step, alpha_range, num_steps):
    '''
    Perform variational Monte Carlo optimization to find the optimal alpha parameter.

    Parameters:
    - energy_function: A function f(r, alpha) that calculates the energy given a position r and alpha.
    - probability_function: A function prob(r, alpha) that computes the probability of a configuration given alpha.
    - initial_r: Initial position.
    - r_step: Step size for the position update.
    - alpha_range: A tuple (alpha_min, alpha_max) specifying the range of alpha values to explore.
    - num_steps: Number of Monte Carlo steps.

    Returns:
    - optimal_alpha: The optimal alpha parameter.
    - energy_profile: Tuple containing alpha values and corresponding energy averages.
    '''
    initial_position = initial_r
    alpha_list = np.linspace(alpha_range[0], alpha_range[1], 30)
    energy_profile = []

    for alpha in alpha_list:
        current_alpha = alpha
        r_values = [initial_position]

        for _ in range(num_steps):
            new_position = initial_r + r_step * np.random.uniform(-1, 1)

            current_probability = np.min([1, probability_function(new_position, current_alpha) / probability_function(initial_r, current_alpha)])
            if np.random.uniform(0, 1) <= current_probability:
                initial_r = new_position
            r_values.append(initial_r)

        avg_energy = np.mean([energy_function(r, current_alpha) for r in r_values])
        energy_profile.append(avg_energy)

    min_energy_index = np.argmin(energy_profile)
    optimal_alpha = alpha_list[min_energy_index]
    return optimal_alpha, (alpha_list, energy_profile)
