# here I have to take the area where I want a valid approximation (defined as a shpere x.T * x V<1), evalyìuate the dynamics there and then do a polynomial fitting
#the approximation is parameterizwed as in the AUtomatica's paper.
# we take the coefficients of the polynomial defining the algebraic cycle C; the V; the number of samples to evaluate in each level curve.
#We return the coefficients of the polynomial P such that we can simply use them also in JULIA.

import numpy as np
import os
from scipy.special import comb
import Approx_ciclo as AC

def Dynamic_approximation(dim_space,deg_P,gamma_out,gamma_int,NoS_per_level,diff_coeff,deg_diff, dynamic_fun):  #this is general, given a python function with the system dynamics.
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
    levels = np.linspace(gamma_int, gamma_out, int(30*(gamma_out-gamma_int)))

    # Get dimension from C, that has (n-1) elements
    n = dim_space  #hardcoding vigliacco, ma sono pigro
    
    n_monomials = comb(n+deg_P, deg_P, exact=True)  #number of monomials up to degree deg_P in n variables
    
    A= [] #va bene se le inizializzo come liste e poi le trasdformo in vettori numpy?
    b= []
    
    
    #n_monomials = comb(n+deg_P, deg_P, exact=True)  #number of monomials up to degree deg_P in n variables
    #column_A=n_monomials*n*(n-1) + n_monomials
    print('LIVELLI CONSIDERATI:',levels)
    for level in levels:
        # Number of samples for this level curve = level * NoS_per_level
        n_samples = int(max(level,0.1) * NoS_per_level)  #qui magari si può scegliere meglio
        
        # Generate random points on unit n-sphere
        #points = sample_n_sphere_equidistant(n, n_samples)
        points = sample_n_sphere(n, n_samples)
        
        #points = sample_square_boundary(n, n_samples)
        
        # Scale points by level (since V is assumed to be an n-sphere)
        level_points = level * points
        
        #ora aggiungo righe a problema di ottimo:
        samples_arr = np.array(level_points)    
        
          
        #NOW I BUILD THE LEAT SQUARE PROBLEM USING THE SAMPLES
        
        for p in samples_arr:
            X=AC.Apply_Inverse_Diffeomorphism(p,diff_coeff,deg_diff)  #prima torno in X
            din_evaluation_x=dynamic_fun(X) # quindi guardo che valore ha la dinamica
            din_evaluation=AC.Apply_Diffeomorphism(din_evaluation_x, diff_coeff,deg_diff)  # e riporto la dinamica su Zin the point p, transformed in the new coordinates
            
            monomial_evaluation=compute_monomials(p, deg_P)
            C,ni=Evaluate_Cycle(p)
            
            vec_C=monomial_evaluation*C[0]  #this is a vector of n_monomials
            for k in range(1,n-1):  #for each element of C
                vec_C=np.concatenate((vec_C,monomial_evaluation*C[k]), axis=0)  #this is a vector of n_monomials*n
                #print('dim Vec_C=',vec_C.shape)
        
            for j in range(0,n): #per ogni dimesnione mi creo la riga della matrice di coeff
                samples.append(level_points[j,:])
                row_A=np.concatenate((np.zeros(n_monomials*(n-1)*j) ,vec_C,np.zeros(n_monomials*(n-1)*(n-1-j)),monomial_evaluation*ni[j] ), axis=0)
                A.append(row_A)
                
                #print('\n ROW A: ',row_A, '\n  - ', vec_C)
            
            
            b.append(din_evaluation[0])
            b.append(din_evaluation[1])
            #print(A)
            
            #print('\n',b)
            
    #at the end I solve the least square problem
    A_arr=np.array(A)
    b_arr=np.array(b)
    #print('\n print primi 5 valroi A e b:',A_arr[:,0:5], ' - \n b:', b_arr[0:5])
    print('\n dimension A', A_arr.shape, 'whose rank is:', np.linalg.matrix_rank(A_arr))
    print(' dimension b', b_arr.shape)
    #print('A shape: ',A_arr.shape)
    optimal_P, residuals, rank, s = np.linalg.lstsq(A_arr, b_arr, rcond=None)
    
    #the optimal P is a vector of (n*(n-1)+1)*coeffbin(n+d,d) elements
    # Now I want to reshap the first n*(n-1)*coeffbin(n+d,d) elements into a matrix P_opt of dimensions n*(n-1), whose elements are vectors of coeffbin(n+d,d) elements
    # the remaing coeffbin(n+d,d) will be the vector alpha_opt
    
    P_opt = optimal_P[:(n*(n-1)*n_monomials)].reshape((n, n-1, n_monomials))
    
    #print('\n P VEC opt ha dim:', optimal_P.shape)
    
    # Get the remaining coefficients for alpha
    alpha_opt = optimal_P[(n*(n-1)*n_monomials):]

    return P_opt, alpha_opt, residuals  #optimal_P is a vector of n*n_monomials elements
    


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

def sample_square_uniform(n, num_samples, random=False):
    """
    Generate samples from a n-dimensional square centered at origin with side length 1.
    Can generate either random uniform samples or a grid of equidistant points.
    
    Parameters:
    - n: dimension of the space
    - num_samples: approximate number of points to generate
    - random: if True, generate random uniform samples; if False, generate grid points
    
    Returns:
    - points: array of points in the n-dimensional square [-0.5, 0.5]^n
    """
    if random:
        # Generate random uniform samples
        points = np.random.uniform(-0.5, 0.5, (num_samples, n))
        return points
    else:
        # Calculate number of points per dimension to get approximately num_samples total points
        points_per_dim = int(np.ceil(num_samples ** (1/n)))
        
        # Generate grid points in each dimension
        grid_points = np.linspace(-0.5, 0.5, points_per_dim)
        
        # Create meshgrid for all dimensions
        mesh = np.meshgrid(*[grid_points for _ in range(n)])
        
        # Reshape to get all points
        points = np.vstack([dim_points.flatten() for dim_points in mesh]).T
        
        # If we have too many points, randomly subsample
        if len(points) > num_samples:
            indices = np.random.choice(len(points), num_samples, replace=False)
            points = points[indices]
            
        return points

def sample_square_boundary(n, num_samples, random=False):
    """
    Generate samples from the boundary of a n-dimensional square centered at origin with side length 1.
    Can generate either random uniform samples or equidistant points on the boundary.
    
    Parameters:
    - n: dimension of the space
    - num_samples: approximate number of points to generate
    - random: if True, generate random uniform samples; if False, generate equidistant points
    
    Returns:
    - points: array of points on the boundary of the n-dimensional square [-0.5, 0.5]^n
    """
    if random:
        # Calculate how many points to put on each face
        points_per_face = num_samples // (2*n)
        points = []
        
        for dim in range(n):
            for sign in [-0.5, 0.5]:
                # Generate random points for other dimensions
                face_points = np.random.uniform(-0.5, 0.5, (points_per_face, n))
                face_points[:, dim] = sign  # Set the fixed dimension
                points.append(face_points)
                
        points = np.vstack(points)
        return points
    else:
        # Calculate points per face edge to get approximately num_samples total points
        points_per_edge = int(np.ceil((num_samples/(2*n)) ** (1/(n-1))))
        points = []
        
        # Generate grid on each face
        grid_points = np.linspace(-0.5, 0.5, points_per_edge)
        
        for dim in range(n):
            # Create meshgrid for n-1 dimensions
            mesh_dims = [grid_points for _ in range(n-1)]
            mesh = np.meshgrid(*mesh_dims)
            
            # Generate points for both faces in this dimension
            for sign in [-0.5, 0.5]:
                face_points = np.ones((points_per_edge**(n-1), n)) * 0
                for i in range(n-1):
                    face_points[:, (dim+i+1)%n] = mesh[i].flatten()
                face_points[:, dim] = sign
                points.append(face_points)
        
        points = np.vstack(points)
        
        # If we have too many points, randomly subsample
        if len(points) > num_samples:
            indices = np.random.choice(len(points), num_samples, replace=False)
            points = points[indices]
            
        return points

def sample_n_sphere_equidistant(n, num_samples):
    """
    Generate approximately equidistant points on n-sphere surface.
    Uses different methods based on dimension:
    - For n=2: Uses equal angular spacing
    - For n=3: Uses Fibonacci spiral points
    - For n>3: Uses hypercube projection method
    
    Parameters:
    - n: dimension of the sphere
    - num_samples: approximate number of points to generate
    
    Returns:
    - points_normalized: array of points on unit n-sphere
    """
    if n == 2:
        # For 2D, use equal angular spacing
        theta = np.linspace(0, 2*np.pi, num_samples, endpoint=False)
        points = np.column_stack((np.cos(theta), np.sin(theta)))
        return points
        
    elif n == 3:
        # For 3D, use Fibonacci spiral points
        phi = (1 + np.sqrt(5)) / 2  # golden ratio
        indices = np.arange(num_samples)
        
        theta = 2 * np.pi * indices / phi
        z = 1 - (2 * indices + 1) / num_samples
        radius = np.sqrt(1 - z*z)
        
        points = np.column_stack([
            radius * np.cos(theta),
            radius * np.sin(theta),
            z
        ])
        return points
        
    else:
        # For higher dimensions, use hypercube projection
        # Generate points on hypercube surface
        points = []
        side_points = int(np.ceil(num_samples**(1/(n-1))))
        
        # Generate grid on each face of the hypercube
        for dim in range(n):
            # Generate points with one coordinate fixed at 1 or -1
            grid = np.linspace(-1, 1, side_points)
            mesh = np.meshgrid(*[grid]*(n-1))
            
            # Combine coordinates
            for sign in [-1, 1]:
                face_points = np.ones((side_points**(n-1), n))
                for i in range(n-1):
                    face_points[:, (dim+i+1)%n] = mesh[i].flatten()
                face_points[:, dim] = sign
                points.append(face_points)
        
        points = np.vstack(points)
        
        # Project onto sphere by normalizing
        norms = np.sqrt(np.sum(points**2, axis=1))
        points_normalized = points / norms[:, np.newaxis]
        
        # If we have too many points, subsample
        if len(points_normalized) > num_samples:
            indices = np.random.choice(len(points_normalized), num_samples, replace=False)
            points_normalized = points_normalized[indices]
            
        return points_normalized


def Evaluate_Cycle(X):
    """
    Evaluate the algebraic cycle C, i.e., the unit circle, at point X. It returns also the value oof akernel basis.
    """
    n=X.size
    ni=np.zeros(n)
    if n<2:
        print('non va bene hombre')
        return
    C=np.zeros(n-1)
    C[0]=X[0]**2 + X[1]**2 -1.0  #assumiamo che il ciclo algebrico sia la circonferenza unitaria
    for i in range(1,n-1):
        C[i]=X[i]  #assumiamo che il ciclo algebrico sia la circonferenza unitaria
    
    #the kernel basis for the unit circle is this one
    ni[0]=X[1]
    ni[1]=-X[0]  
    for i in range(2,n):
        ni[i]=0
    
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


####### qui ora applichiamo l'approx della dinamica, che deve essere gia su z, quindi applicato gia' e' il diffeomorfismo
    
def Apply_ApproximatedDynamics(X_, P, alpha, deg_approx): #magari grado diff si può interferire, ma vabbè
    """
    Simulate approximated dynamics at a point X .
    X is a 1D numpy array of dimension n.
    the approximation is dot_X= P*m_x*C + alpha*m_x*ni, where m_x is the vector of monomials up to deg_approx in X, and ni is the kernel base of the cycle C
    the cycle is supposed to be the unit circle, since we assume to have just applied the diffeomorphism
    """
    X=np.asarray(X_)
    n=X.shape[0]
    f_approx=np.zeros(n)
    
    m_X=compute_monomials(X, deg_approx)
    C,ni=Evaluate_Cycle(X)
    
    #now build P and alpha ingolbing the monomials
    alpha_x=alpha @ m_X
    P_x= P @ m_X 
    #print('P: ',P_x)
    #print('alpha',alpha_x)
    
    f_approx= P_x @ C + alpha_x * ni  # e speriamo che il signore sia con noi
    
    
    return f_approx


def Apply_ApproximatedDynamics_t(t, X_, P, alpha, deg_approx): #magari grado diff si può interferire, ma vabbè
    """
    Simulate approximated dynamics at a point X .
    X is a 1D numpy array of dimension n.
    the approximation is dot_X= P*m_x*C + alpha*m_x*ni, where m_x is the vector of monomials up to deg_approx in X, and ni is the kernel base of the cycle C
    the cycle is supposed to be the unit circle, since we assume to have just applied the diffeomorphism
    """
    X=np.asarray(X_)
    n=X.shape[0]
    f_approx=np.zeros(n)
    
    m_X=compute_monomials(X, deg_approx)
    C,ni=Evaluate_Cycle(X)
    
    
    #now build P and alpha ingolbing the monomials
    alpha_x=alpha @ m_X
    P_x= P @ m_X 
    #print('de -- ',P_x)
    #print('P: ',P_x)
    #print('alpha',alpha_x)
    
    f_approx= P_x @ C + alpha_x * ni  # e speriamo che il signore sia con noi
    
    
    return f_approx

##################################     TO APPLY THE DIFFEOMORPHISM IN 5 STEPS
