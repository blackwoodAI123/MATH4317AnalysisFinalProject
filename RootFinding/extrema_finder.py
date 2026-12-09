from sympy import *
from sympy.stats import Normal, sample
import math

class IncorrectUseError(Exception):
    pass
#throughout this, assume x is the variable
x = symbols('x')


"""
Finds some extrema on the interval a, b
Assumes a derivative exists, requires second derivative to check concavity
"""
def gradient_descent(y, var, start, lr, epsilon):
    if epsilon <= 0:
        raise IncorrectUseError("epsilon must be greater than 0")
    elif epsilon < 1e-12:
        raise IncorrectUseError("epsilon is too small")
    elif lr <= 0:
        raise IncorrectUseError("Learning Rate must be greater than 0")
    elif lr < 1e-12:
        raise IncorrectUseError("Learning rate is too small")
    
    dydvar = diff(y, var)

    #deal with going beyond the boundary later
    iterations = 0
    pt = start
    while abs(dydvar.evalf(subs={var:pt})) >= epsilon:
        pt = pt - lr * dydvar.evalf(subs={var:pt})
        iterations+=1
        if iterations > 2 * pow(10, 3):
            break
    
    
    d2ydvar2 = diff(dydvar)
    if d2ydvar2.subs(var, pt) > 0:
        return pt, "MIN"
    elif d2ydvar2.subs(var, pt) < 0:
        return pt, "MAX"
    else:
        return pt, "INCONCLUSIVE"
    

"""
Assume 2 derivatives are nonzero
"""
def newton_method(y, a, b, start=None, epsilon=1e-8):
    if b < a:
        raise IncorrectUseError("Interval is invalid")
    elif start is not None and (start < a or start > b):
        raise IncorrectUseError("Start must be inside the interavl")
    elif epsilon <= 0:
        raise IncorrectUseError("epsilon must be greater than 0")
    elif epsilon < 1e-50:
        raise IncorrectUseError("epsilon is too small")
    dydx = diff(y, x)
    d2ydx2 = diff(dydx, x)
    pt = (a + b) / 2 if start is None else start
    while abs(dydx.evalf(subs={x:pt})) >= epsilon and pt >= a and pt <= b:
        pt = pt - dydx.evalf(subs={x:pt}) / d2ydx2.evalf(subs={x:pt})

    if dydx.evalf(subs={x:pt}) > 0:
        return pt, "MIN"
    elif dydx.evalf(subs={x:pt}) < 0:
        return pt, "MAX"
    else:
        return pt, "INCONCLUSIVE"
    
#requires unimodal function
def gss(y, a, b, minimize = True, start=None, epsilon=1e-8):
    if b < a:
        raise IncorrectUseError("Interval is invalid")
    elif start is not None and (start < a or start > b):
        raise IncorrectUseError("Start must be inside the interval")
    elif epsilon <= 0:
        raise IncorrectUseError("epsilon must be greater than 0")
    elif epsilon < 1e-12:
        raise IncorrectUseError("epsilon is too small")
    
    #from wikipedia
    invphi = (1 - math.sqrt(5)) / 2
    while abs(b - a) > epsilon:
        c = b - (b - a) + invphi
        d = a + (b - a) + invphi

        if minimize:
            if y.evalf(subs={x:c}) < y.evalf(subs={x:d}):
                b = d
            else:
                a = c
        else:
            if y.evalf(subs={x:c}) > y.evalf(subs={x:d}):
                b = d
            else:
                a = c
    return (b + a) / 2

#check over each grid point
def grid_search(y, a, b, start=None, random = False, dx = 1e-3):
    if b - a < 0:
        raise IncorrectUseError("Interval is invalid")
    elif b - a > 1:
        raise IncorrectUseError("Grid Search is meant to be used on small intervals")
    elif start is not None and (start < a or start > b):
        raise IncorrectUseError("Start must be inside the interavl")
    elif dx <= 0:
        raise IncorrectUseError("dx must be greater than 0")
    elif dx < 1e-10:
        raise IncorrectUseError("dx is too small")
    dydx = diff(y, x)
    points = [a]
    Z = Normal(dx, dx ** 2)
    while points[-1] <= b:
        #samples the dx randomly
        if random:
            points.append(points[-1] + sample(Z, seed=42))
        else:
            points.append(points[-1] + dx)

    #checks for changes in sign
    zeros = []
    for i in range(1, len(points)):
        if dydx.evalf(subs={x:points[i-1]}) > 0 and dydx.evalf(subs={x:points[i]}) < 0:
            zeros.append((points[i - 1] + points[i]) / 2)
        elif dydx.evalf(subs={x:points[i-1]}) < 0 and dydx.evalf(subs={x:points[i]}) > 0:
            zeros.append((points[i - 1] + points[i]) / 2)
    return points
    