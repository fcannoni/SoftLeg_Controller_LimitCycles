# here I have to take the area where I want a valid approximation (defined as a shpere x.T * x V<1), evalyìuate the dynamics there and then do a polynomial fitting
#the approximation is parameterizwed as in the AUtomatica's paper.
# we take the coefficients of the polynomial defining the algebraic cycle C; the V; the number of samples to evaluate in each level curve.
#We return the coefficients of the polynomial P such that we can simply use them also in JULIA.

import pinocchio as pin
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory
from rlg_quad_controller.utils import kinematic_functions as KF
from rlg_quad_controller.utils import carrotchain_cycle_reference as CCR
from Din_ControlledSoftLeg import Take_Xiddot_Softleg_PC
from scipy.special import comb

def Dynamic_approximation_SoftLeg(dim_space,deg_P,gamma_out,gamma_int,NoS_per_level,cycle,Kp,Kd,h_landing,dx,l,Ts):
    """
    Sample points from n-sphere level sets of V
    
    Parameters:
    - ASSUMIAMO IL CICLO ALGEBRICO ESSERE LA CIRCONFERENZA UNITARIA
    - gamma_out,in: we approximate the dynamics in the point internal to the phere of radius gamma_out and external to the sphere of radius gamma_int
    - NoS_per_level: base number of samples per level
    - deg_P: degree of the approximating polynomial
    - others parameters are specific of the control on the soft leg
    
    Returns:
    - samples: array of sampled points
    """
    
    # Initialize array to store all sampled points
    samples = []
    # Create array of level values from 0.01 to 1
    levels = np.linspace(gamma_int, gamma_out, int(10*(gamma_out-gamma_int)))
    # Get dimension from C, that has (n-1) elements
    n = dim_space  #hardcoding vigliacco, ma sono pigro
    
    n_monomials = comb(n+deg_P, deg_P, exact=True)  #number of monomials up to degree deg_P in n variables
    
    A= [] #va bene se le inizializzo come liste e poi le trasdformo in vettori numpy?
    b= []
    
    
    #n_monomials = comb(n+deg_P, deg_P, exact=True)  #number of monomials up to degree deg_P in n variables
    #column_A=n_monomials*n*(n-1) + n_monomials
    
    for level in levels:
        # Number of samples for this level curve = level * NoS_per_level
        n_samples = int(max(level,0.1) * NoS_per_level)  #qui magari si può scegliere meglio
        
        # Generate random points on unit n-sphere
        points = sample_n_sphere(n, n_samples)
        
        # Scale points by level (since V is assumed to be an n-sphere)
        level_points = level * points
        
        #ora aggiungo righe a problema di ottimo:
        samples_arr = np.array(level_points)    
        
          
        #NOW I BUILD THE LEAT SQUARE PROBLEM USING THE SAMPLES
        
        for p in samples_arr:
            din_evaluation=Take_Xiddot_Softleg_PC(p[0],p[1],cycle,Kp,Kd,h_landing,dx,l,Ts)
            monomial_evaluation=compute_monomials(p, deg_P)
            C,ni=Evaluate_Cycle(p)
            
            vec_C=monomial_evaluation*C[0]  #this is a vector of n_monomials
            for k in range(1,n):  #for each element of C
                vec_C=np.concatenate((vec_C,monomial_evaluation*C[k]), axis=0)  #this is a vector of n_monomials*n
            
        
            for j in range(0,n): #per ogni dimesnione mi creo la riga della matrice di coeff
                samples.append(level_points[j,:])
                row_A=np.concatenate((np.zeros(n_monomials*(n-1)*j) ,vec_C,np.zeros(n_monomials*(n-1)*(n-1-j),monomial_evaluation*ni[j]) ), axis=0)
                A.append(row_A)
            
            
            b.append(din_evaluation.T)
            
    #at the end I solve the least square problem
    A_arr=np.array(A)
    b_arr=np.array(b)
    #print('A shape: ',A_arr.shape)
    #print('b shape: ',b_arr.shape)
    #print('A: ',A_arr)
    #print('b: ',b_arr)
    optimal_P, residuals, rank, s = np.linalg.lstsq(A_arr, b_arr, rcond=None)
    
    #matrix P returned is (n)x(n-1) and in eache element there is the coeff of the polyn of deg deg_P
    
    return optimal_P  #ritorno le valutazioni della dinamica e i punti in cui sono state fatte


def sample_n_sphere(n, num_samples):
    """
    Generate uniform random samples on n-sphere surface
    Using the Gaussian sampling method
    """
    # Generate random Gaussian samples
    points = np.random.normal(0, 1, (num_samples, n))
    
    # Normalize each point to lie on unit sphere
    norms = np.sqrt(np.sum(points**2, axis=1))
    points_normalized = points / norms[:, np.newaxis]
    
    return points_normalized


def Evaluate_Cycle(X):
    """
    Evaluate the algebraic cycle C, i.e., the unit circle, at point X. It returns also the value oof akernel basis.
    """
    n=len(X)
    ni=np.zeros(len(X))
    if n<2:
        print('non va bene hombre')
        return
    C=np.zeros(n)
    C[0]=X[0]**2 + X[1]**2 -1.0  #assumiamo che il ciclo algebrico sia la circonferenza unitaria
    for i in range(2,n):
        C[i]=X[i]  #assumiamo che il ciclo algebrico sia la circonferenza unitaria
    
    #the kernel basis for the unit circle is this one
    ni[0]=X[1]
    ni[1]=-X[0]  
    
    return C, ni

def compute_monomials(X, d):
    """
    Compute all monomials up to degree d for the given variables X
    
    Parameters:
    - X: array of variables [x1, x2, ..., xn]
    - d: maximum degree of monomials
    
    Returns:
    - array of monomial evaluations.. they are ordered starting in ascending order of degree and inside in ascending order of variables
    """
    n = len(X)
    monomials = []
    
    # Generate all possible combinations of exponents
    from itertools import combinations_with_replacement
    
    # For each degree from 0 to d
    for curr_deg in range(d + 1):
        # Get all possible combinations of n variables with sum = curr_deg
        for comb in combinations_with_replacement(range(n), curr_deg):
            # Initialize exponents array
            exponents = np.zeros(n, dtype=int)
            
            # Count occurrences of each variable in combination
            for idx in comb:
                exponents[idx] += 1
            
            # Compute monomial value
            value = 1
            for i, exp in enumerate(exponents):
                value *= X[i] ** exp
            
            monomials.append(value)
    
    return np.array(monomials)
    
    
    
    
    