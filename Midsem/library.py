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

