import numpy as np
import math  
import random  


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