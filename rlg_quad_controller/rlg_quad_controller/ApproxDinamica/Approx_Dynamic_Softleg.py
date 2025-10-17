# Here I want a function that takes a the smoothed and stance-only version of a cycle as a .csv file: so, it approximate the cycle as a lgebraic and return the approximatted dynamic of the softleg such that the smoothed cycle is a cycle for the polynomial dynamic.
#we perform the approximation in the variables z after appliyng the diff2circle, and the approximated dynamic is valid only beetwen circles of radium gamm_int and gamma_out

import numpy as np
from scipy.integrate import solve_ivp
import Approx_ciclo as AC
from scipy.io import savemat, loadmat
import Approz_dinamica as AD
import os
import csv
from Approx_Cycle_Softleg import Approx_Cycle_Softleg
from scipy.special import comb
from Approz_dinamica import sample_n_sphere, Evaluate_Cycle, compute_monomials

#first, the ausiliar function to apply the diffeomorphism 

from scipy.io import loadmat
import numpy as np
import Approx_ciclo as AC
from Din_ControlledSoftLeg import Take_Xiddot_Softleg_PC

from scipy.io import loadmat, savemat

def Appliyng_5steps_Diffeomorphism(X,D):  #its just a 2D function
    
    #I load everything
    #D = loadmat(struct_diff_MAT)
    
    m=D['trans_vec'].ravel()
    n=D['scal_vec'].ravel()
    R=D['R']
    diff_coeff_1=np.array(D['coeff_opt1']).ravel()
    diff_coeff_2=D['coeff_opt2'].ravel()
    diff_degree=int(D['grado_diff'])
    
    #first we translate and scale the cycle
    Z1=X-m
    Z2=Z1/n
    
    #(Z2)
    #print(diff_coeff_1)
    
    #the we apply the firts diff
    Z3=AC.Apply_Diffeomorphism(Z2, diff_coeff_1, diff_degree)
    
    #then we rotate of R
    Z4=R @ Z3
    
    #then we apply the second diff:
    Z5=AC.Apply_Diffeomorphism(Z4, diff_coeff_2, diff_degree)
    
    return Z5


def Appliyng_Inverse_5steps_Diffeomorphism(Z5,D):
    
    #first I load everything
    #D = loadmat(struct_diff_MAT)
    
    m=D['trans_vec'].ravel()
    n=D['scal_vec'].ravel()
    R=D['R']
    diff_coeff_1=np.array(D['coeff_opt1']).ravel()
    diff_coeff_2=D['coeff_opt2'].ravel()
    diff_degree=int(D['grado_diff'])
    
    #first we apply the inverse of the second diff:
    Z4=AC.Apply_Inverse_Diffeomorphism(Z5, diff_coeff_2, diff_degree)
    
    #then we rotate of R.T
    Z3=R.T @ Z4
    
    #the we apply the inverse of the firts diff
    Z2=AC.Apply_Inverse_Diffeomorphism(Z3, diff_coeff_1, diff_degree)
    
    
    Z1=Z2*n
    
    X=Z1+m
    
    return X

####### Then the true function approximator

def Approx_Dynamic_Softleg(SMOOTH_CYCLE_csv, STANCE_CYCLE_csv, diff_deg, polydyn_deg ,gamma_out,gamma_int, save):
    '''
    Here I want a function that takes a the smoothed and stance-only version of a cycle as a .csv file: so, it approximate the cycle as a lgebraic and return the approximatted dynamic of the softleg such that the smoothed cycle is a cycle for the polynomial dynamic.
    we perform the approximation in the variables z after appliyng the diff2circle, and the approximated dynamic is valid only beetwen circles of radium gamm_int and gamma_out
    We return the coeff of the mat of diffeomorphism and the coeff of the dynamics, if 'save' is true we also save them as .mat
    '''
    #First I fix some parameters, the we see:
    NoS_per_level=200 
    theta_rot_diff=0.0
    n=2
    Kp=100
    Kd=1
    ### these followings works sometimes
    #Kp=0.5  
    #Kd=0.05
    #######
    h_landing=0.3
    dx=0.05
    l=0.19
    Ts=1/350
    
    #Then I load the stance part of the cycle, that I use in the control:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, STANCE_CYCLE_csv)
    cycle_list = []
    # Use file_path (absolute path relative to this script) when opening the CSV so the script
    # works even if the current working directory is different.
    with open(file_path , newline='') as f_prr:  #parametri dell'esperimento sono i valori nel nome del csv
        reader_prr = csv.reader(f_prr)
        headers = next(reader_prr)  # salta l’intestazione
        for row in reader_prr:
            # row è [q1, q2]
            xi,xi_dot = row
            cycle_list.append([float(xi), float(xi_dot)])   
    stance_cycle=np.array(cycle_list)
    
    
    
    # So, begin approximating the limit cycle
    
    mat_diff=Approx_Cycle_Softleg(SMOOTH_CYCLE_csv,diff_deg,theta_rot_diff)  # i use theta=0.0, there is no problem
    
    print("CYCLE APPROXIMATED")
    ################### PROVA
    
    # Initialize array to store all sampled points
    samples = []
    # Create array of level values from 0.01 to 1
    levels = np.linspace(gamma_int, gamma_out, int(100*(gamma_out-gamma_int)))

    # Get dimension from C, that has (n-1) elements
    
    n_monomials = comb(n+polydyn_deg, polydyn_deg, exact=True)  #number of monomials up to degree deg_P in n variables
    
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
            #print("\n",p)
            X=Appliyng_Inverse_5steps_Diffeomorphism(p,mat_diff)
            din_evaluation_x=Take_Xiddot_Softleg_PC(X[0],X[1],stance_cycle,Kp,Kd,h_landing,dx,l,Ts)
            
            din_evaluation=Appliyng_5steps_Diffeomorphism(din_evaluation_x,mat_diff)
            
            monomial_evaluation=compute_monomials(p, polydyn_deg)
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
    
    mat_P = {'P_opt': np.asarray(P_opt),
        'alpha_opt': np.asarray(alpha_opt).ravel(),
        'residuals': np.asarray(residuals).ravel() if residuals is not None else np.array([]),
        'SMOOTH_CYCLE': np.array(SMOOTH_CYCLE_csv, dtype=object),
        'polydyn_deg': np.array(polydyn_deg).reshape(()),
    }
    
    if save:
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        #save diff -  first I find the jump heigth
        file_path = os.path.join(current_dir, SMOOTH_CYCLE_csv)
        cycle_list = []
        # open using the absolute path so the script works regardless of CWD
        with open(file_path , newline='') as f_prr:  #parametri dell'esperimento sono i valori nel nome del csv
            reader_prr = csv.reader(f_prr)
            headers = next(reader_prr)  # salta l’intestazione
            for row in reader_prr:
                xi,xi_dot = row
                cycle_list.append([float(xi), float(xi_dot)])
        cycle=np.array(cycle_list)
        h_jump= np.max(cycle[:,0])
        # then I save it
        file_name_diff="diff_cycle_h"+str(h_jump)+"_deg"+str(diff_deg)+"2.mat"
        mat_filename = os.path.join(current_dir, file_name_diff)
        savemat(mat_filename, mat_diff)
        
        #save dyn:
        file_name_dyn="Dyn_approx_h"+str(h_jump)+"_deg"+str(polydyn_deg)+"_g_"+str(gamma_int)+"_"+str(gamma_out)+"2.mat"
        mat_filename = os.path.join(current_dir, file_name_dyn)
        savemat(mat_filename, mat_P)
        

    return mat_diff, mat_P  #optimal_P is a vector of n*n_monomials elements


def load_mat_P_struct(mat_P_dict, n=2):
    """
    Reconstruct objects saved in a mat_P-like dictionary produced by Approx_Dynamic_Softleg.

    Inputs:
      mat_P_dict : dict-like object containing keys exactly as produced by Approx_Dynamic_Softleg:
                   'P_opt', 'alpha_opt', 'residuals', 'SMOOTH_CYCLE', 'polydyn_deg'
      n : int, number of state dimensions (default 2)

    Returns:
      A dict with keys:
        'P_opt' : ndarray shaped (n, n-1, n_monomials)
        'alpha_opt' : 1D ndarray
        'residuals' : 1D ndarray
        'SMOOTH_CYCLE' : original value stored (string or array)
        'polydyn_deg' : integer polynomial degree

    The function is defensive: it accepts P_opt either flattened or in the correct shape.
    """
    if not isinstance(mat_P_dict, dict):
        # try to coerce from MATLAB struct loaded with scipy (which may be numpy.ndarray of shape (1,))
        try:
            mat_P_dict = dict(mat_P_dict)
        except Exception:
            raise ValueError("mat_P_dict must be a dict-like object")

    # polydyn_deg may be stored as a 0-d numpy array; coerce to int
    polydyn_deg_raw = mat_P_dict.get('polydyn_deg')
    if polydyn_deg_raw is None:
        raise KeyError("polydyn_deg missing from mat_P_dict")
    polydyn_deg = int(np.asarray(polydyn_deg_raw).item())

    # compute number of monomials
    n_monomials = comb(n + polydyn_deg, polydyn_deg, exact=True)

    # P_opt: may be stored as flat vector or already as array with shape (n, n-1, n_monomials)
    P_raw = np.asarray(mat_P_dict.get('P_opt'))
    expected_shape = (n, n-1, int(n_monomials))
    if P_raw.size == 0:
        P_opt = np.zeros(expected_shape)
    elif P_raw.ndim == 1:
        P_opt = P_raw.reshape(expected_shape)
    else:
        # try to reshape/cast if necessary
        if P_raw.shape == expected_shape:
            P_opt = P_raw
        else:
            try:
                P_opt = P_raw.reshape(expected_shape)
            except Exception:
                raise ValueError(f"Cannot reshape P_opt of shape {P_raw.shape} to expected {expected_shape}")

    alpha_opt = np.asarray(mat_P_dict.get('alpha_opt', [])).ravel()
    residuals = np.asarray(mat_P_dict.get('residuals', [])).ravel()

    # SMOOTH_CYCLE may be stored as an object-dtype ndarray containing the CSV filename or the cycle array
    smooth_raw = mat_P_dict.get('SMOOTH_CYCLE', None)
    if smooth_raw is None:
        SMOOTH_CYCLE = None
    else:
        smooth_arr = np.asarray(smooth_raw)
        # try to extract scalar string if present
        if smooth_arr.dtype == object and smooth_arr.size == 1:
            try:
                SMOOTH_CYCLE = smooth_arr.item()
            except Exception:
                SMOOTH_CYCLE = smooth_arr
        else:
            SMOOTH_CYCLE = smooth_arr

    return {
        'P_opt': P_opt,
        'alpha_opt': alpha_opt,
        'residuals': residuals,
        'SMOOTH_CYCLE': SMOOTH_CYCLE,
        'polydyn_deg': polydyn_deg,
        'n_monomials': int(n_monomials)
    }
    
    
    ##### so the main:
    
    
if __name__ == "__main__":
    
    SMOOTH_CSV='CYCLE_SMOOTH_hi025mu1f500hj005hl03dxi005dxl005.csv'
    STANCE_CSV='CYCLE_STANCE_hi025mu1f500hj005hl03dxi005dxl005.csv'
    
    mat_diff, mat_P= Approx_Dynamic_Softleg(SMOOTH_CSV, STANCE_CSV, 3, 3 ,1.3,0.7, True)