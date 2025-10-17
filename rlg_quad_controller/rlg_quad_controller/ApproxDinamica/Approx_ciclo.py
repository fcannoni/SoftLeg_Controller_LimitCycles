

import numpy as np
from scipy.special import comb
from scipy.io import loadmat
import math
from casadi import *

def Diffeomorphism2Circle(cycle,grado_diff):
    """
    Return the coefficients of the diffeomorphism that maps the limit cycle into a circle.
    The coefficients have to multiply the monomials obtained with the python functions below to give you the exact diffeomorphism.
    With more than 3 dimensions the inverse of the diffeomorphism can be of high order, so the method is no suggested.
    
    Parameters:
    - the cycle given as a sequence of points
    - the degree of the polynomial diffeomorphism
    
    Returns:
    - diffeomorphism coefficients, max_error of LS, contraint_value 
    """
    
    #a first check
    if cycle is None:
        raise RuntimeError("Il file .mat non contiene la variabile 'cycle'. Controlla il nome.")
    samples = cycle.shape[0]  # come nel MATLAB: prendo un giro (empirico)


    # carico secondo file (se serve)
    # data2 = loadmat('cycle_vanderpol.mat')
    # cycle2 = data2.get('cycle')  # decommenta se necessario

    # ------------------------
    #grado_diff = 3  # come nel codice MATLAB

    dim_system = cycle.shape[1]
    samples = cycle.shape[0]

    # calcolo n_monomi per ogni componente
    from math import comb  # python3.8+
    n_monomi = np.zeros(dim_system, dtype=int)
    n_coeff_ottimizazione = 0
    for i in range(1, dim_system+1):  # i MATLAB era 1..dim_system
        n_monomi[i-1] = comb(i-1 + grado_diff, grado_diff) + 1
        n_coeff_ottimizazione += n_monomi[i-1]

    n_relazioni = (dim_system - 1) * samples

    if n_relazioni > 5 * n_coeff_ottimizazione:
        print("ok, abbiamo abbastanza coeff, sono:",n_coeff_ottimizazione)

    # --- CasADi symbols ---
    coeff = SX.sym('coeff', n_coeff_ottimizazione)

    # vettore dei residui: inizializziamo simbolicamente
    vect_funzionale = SX.zeros(n_relazioni, 1)

    # Assemblaggio residui — evitiamo il bug j=j+1: prima z1,z2 poi j=3..n
    for i in range(samples):
        x = cycle[i, :]  # numpy 1D
        attuale_j_coeff = 0
        # --- z1 ---
        # secondo MATLAB: diff = coeff(attuale+1) + coeff(attuale+2)*x(1)
        # in python index base 0:
        # i-esimo coeff: coeff[attuale_j_coeff] e coeff[attuale_j_coeff+1]
        z1 = coeff[attuale_j_coeff] + coeff[attuale_j_coeff + 1] * x[0]
        attuale_j_coeff += n_monomi[0]

        # --- z2 ---
        # monomi in funzione delle variabili x(1:j-1) con j=2 -> x[0:1]
        monomi_z2 = create_monomials(x[0:1], grado_diff)  # numpy array
        # primi (n_monomi[1]-1) coeff per i monomi, ultimo coeff moltiplica x(2)
        n_block = n_monomi[1]
        coeff_slice = coeff[attuale_j_coeff : attuale_j_coeff + (n_block - 1)]
        z2 = (coeff_slice.T @ DM(monomi_z2))  # SX scalar
        # aggiungo coeff lineare su x2
        z2 = z2 + coeff[attuale_j_coeff + (n_block - 1)] * x[1]
        attuale_j_coeff += n_block

        # inserisco il residuo del cerchio: posizione (i)*(dim-1) + 0
        offset = i * (dim_system - 1)
        vect_funzionale[offset + 0] = z2**2 + z1**2 - 1

        # --- resto delle componenti j=3..n ---
        for j in range(3, dim_system+1):  # j in 3..dim_system (MATLAB style)
            # monomi su x(1:j-1) -> in python x[0:j-1]
            monomi_j = create_monomials(x[0:(j-1)], grado_diff)
            n_block = n_monomi[j-1]
            # primi n_block-1 coeff moltiplicano i monomi
            coeff_slice = coeff[attuale_j_coeff : attuale_j_coeff + (n_block - 1)]
            val = coeff_slice.T @ DM(monomi_j)
            # ultimo coeff moltiplica x_j (x[j-1] in python)
            val = val + coeff[attuale_j_coeff + (n_block - 1)] * x[j-1]
            # pos in vect_funzionale: offset + (j-2)
            vect_funzionale[offset + (j - 2)] = val
            attuale_j_coeff += n_block

    funzionale = (vect_funzionale.T @ vect_funzionale)[0]  # SX scalar

    # --- Vincolo: prodotto degli elementi diagonali (ultimi coeff di ogni blocco) al quadrato ---
    constraint = SX(1)
    attuale_j_coeff = 0
    x0 = np.zeros(n_coeff_ottimizazione)
    for j in range(1, dim_system+1):
        attuale_j_coeff += n_monomi[j-1]
        # l'ultimo coeff del blocco j è all'indice attuale_j_coeff-1 (0-based)
        idx_last = attuale_j_coeff - 1
        constraint = constraint * coeff[idx_last]**2
        x0[idx_last] = 1.0  # condizione iniziale: 'identità' come in MATLAB

    # --- costruisco NLP e solver IPOPT ---
    print("--- Costruisco NLP e solver IPOPT ---")
    nlp = {'x': coeff, 'f': funzionale, 'g': constraint}
    opts = {'ipopt': {'max_iter': 92}}
    solver = nlpsol('F', 'ipopt', nlp, opts)

    # risolvo: lbg = 0.1, ubg grande
    bound_diag=0.1
    sol = solver(x0 = x0, lbg = bound_diag, ubg = 1e12)  # ubg grande come nel MATLAB

    #print("max_sol =", sol_x.max())
    #print("objective value (f) =", float(sol['f']))
    # la g restituita è il valore del constraint
    g_val = np.array(sol['g']).flatten()
    #print("g value =", g_val.min())
    print("--- finito ---")
    return sol, float(sol['f']), g_val.min()
    
    
def create_monomials(X, d):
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



########## QUI FUNZIONE PER APPLICARE DIFFEOMORFISMO O SUA INVERSA:

def Apply_Diffeomorphism(X_, coeff, grado_diff): #magari grado diff si può interferire, ma vabbè
    """
    Apply the diffeomorphism defined by coeff to the point X.
    X is a 1D numpy array of dimension n.
    coeff is the vector of coefficients obtained from Diffeomorphism2Circle.
    Returns the transformed point as a numpy array.
    """
    X=np.asarray(X_)
    n=X.shape[0]
    n_coeff_perdim=np.zeros(n,dtype=int)
    for i in range(1,n+1):
        n_coeff_perdim[i-1]=comb(i-1 + grado_diff, grado_diff) + 1  
        

    Z=np.zeros(n)  #trasformed variables
    Z[0]= np.array([1.0, X[0]]).T @ coeff[0:n_coeff_perdim[0]]  #z1
    
    index_start= n_coeff_perdim[0]
    for i in range(2,n+1):
        coeff_slice=coeff[index_start: index_start + n_coeff_perdim[i-1]]
        
        
        monomials_base = create_monomials(X[0:i-1], grado_diff).flatten()
        monomials = np.append(monomials_base, X[i-1])
        Z[i-1] = np.dot(coeff_slice, monomials)
        
        index_start= index_start + n_coeff_perdim[i-1]
    
    
    return Z


def Apply_Inverse_Diffeomorphism(Z, coeff, grado_diff):
    """
    Apply the inverse of the diffeomorphism defined by coeff to the point X.
    X is a 1D numpy array of dimension n.
    coeff is the vector of coefficients obtained from Diffeomorphism2Circle.
    Returns the transformed point as a numpy array.
    """
    n=Z.shape[0]
    n_coeff_perdim=np.zeros(n,dtype=int)
    for i in range(1,n+1):
        n_coeff_perdim[i-1]=comb(i-1 + grado_diff, grado_diff) + 1  
        

    X=np.zeros(n)  #trasformed variables
    X[0]= (Z[0] - coeff[0])/coeff[1]
    
    index_start= n_coeff_perdim[0]
    for i in range(2,n+1):
        coeff_slice=coeff[index_start: index_start + n_coeff_perdim[i-1]-1]
        
        monomials = create_monomials(X[0:i-1], grado_diff).flatten()  #monomilas created in the substituted X
        
        X[i-1] = (Z[i-1] - np.dot(coeff_slice, monomials) )/coeff[index_start + n_coeff_perdim[i-1]-1]
        
        index_start= index_start + n_coeff_perdim[i-1]
    
    
    return X


if __name__ == "__main__":
    #proviamo le funzioni in cui si applicano i diffeomorfismi
    X=np.array([1.1,0.5])
    coeff=np.array([0.641728, 0.919861, 3.78,0.641728, 0.919861, 4.78, 1.0])  #just an example
    print(coeff[0:2])
    
    print('\nbau',X)
    bau=Apply_Diffeomorphism(X,coeff,3)
    print('bau',bau)
    
    bau=Apply_Inverse_Diffeomorphism(bau,coeff,3)
    print('bau',bau)
    
    
    
    #print(create_monomials(X,0))
    #print(create_monomials(np.array([0.5]),3))


