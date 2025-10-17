from Approx_ciclo import Diffeomorphism2Circle, create_monomials
import numpy as np
from scipy.io import loadmat, savemat
import os
import csv
import math

############################################################
def Van_der_Pol_cycle():
    # Ottieni il percorso della directory corrente
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Costruisci il percorso completo del file
    #file_path = os.path.join(current_dir, 'ciclo_vanderpol.mat')
    file_path = os.path.join(current_dir, 'ciclo_VanderChain_n2.mat')
    
    try:
        data = loadmat(file_path)
        #cycle = data.get('XX')  # per vand_derPol
        cycle = data.get('ciclo')  # per van der chain
        if cycle is None:
            raise ValueError("La variabile 'ciclo' non è presente nel file .mat")
        #return cycle
        return cycle[:, [0, 1]]  #use it for the chain
    except Exception as e:
        print(f"Errore nel caricamento del file: {e}")
        print(f"Cercando di caricare il file da: {file_path}")
        return None

############################################################
#faccoiamo prova per vedere se si approssima bene il ciclo di van der pol

def SL_Cycle_Loading_normalizing(INPUT_CSV):
    # Ottieni il percorso della directory corrente, qui non lo uso ma lo lascio
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, INPUT_CSV)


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
            
    cycle=np.array(cycle_list)
    
    min_x= np.min(cycle[:,0])
    max_x= np.max(cycle[:,0])
    min_y= np.min(cycle[:,1])
    max_y= np.max(cycle[:,1])
    
    m_x=(max_x + min_x)/2
    m_y=(max_y + min_y)/2
    
    m=[m_x, m_y]
    
    cycle_translated=cycle - [m_x, m_y]
    
    n_x = (max_x - min_x) / 2
    n_y = (max_y - min_y) / 2
    n=[n_x, n_y]

    # --- Step 5: Normalize (scale so width and height = 2)
    cycle_normalized = cycle_translated / [n_x, n_y]

    return cycle_normalized, m, n
def SL_Cycle_Loading(INPUT_CSV):
    # Ottieni il percorso della directory corrente, qui non lo uso ma lo lascio
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, INPUT_CSV)


    cycle_list = []
    # Use file_path (absolute path) here as well.
    with open(file_path , newline='') as f_prr:  #parametri dell'esperimento sono i valori nel nome del csv
        reader_prr = csv.reader(f_prr)
        headers = next(reader_prr)  # salta l’intestazione
        for row in reader_prr:
            # row è [q1, q2]
            xi_dot,xi = row
            cycle_list.append([float(xi), float(xi_dot)])
            
    cycle=np.array(cycle_list)

    return cycle


def check_circle_mapping(cycle, coeff, grado_diff):
        """
        Evaluate how well the diffeomorphism maps points to the unit circle.
        Returns the max and min values of z1^2 + z2^2 (should be close to 1).
        """
        #grado_diff = 3  # come nel codice MATLAB

        dim_system = cycle.shape[1]
        samples = cycle.shape[0]
        transformed_cycle = np.zeros((samples, dim_system))

        # calcolo n_monomi per ogni componente
        from math import comb  # python3.8+
        n_monomi = np.zeros(dim_system, dtype=int)
        n_coeff_ottimizazione = 0
        for i in range(1, dim_system+1):  # i MATLAB era 1..dim_system
            n_monomi[i-1] = comb(i-1 + grado_diff, grado_diff) + 1
            n_coeff_ottimizazione += n_monomi[i-1]

        n_relazioni = (dim_system - 1) * samples

        if n_relazioni > 5 * n_coeff_ottimizazione:
            print("ok, abbiamo abbastanza coeff")

        #ORA I COEFF SONO LA SL, NON QUELLI DI CASADI...ODDIO SI PUO UISARE STESSA FUNZIONE

        # vettore dei residui: inizializziamo simbolicamente
        circle_values = np.zeros((samples,1))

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
            z2 = (coeff_slice.T @ (monomi_z2))  # SX scalar
            # aggiungo coeff lineare su x2
            z2 = z2 + coeff[attuale_j_coeff + (n_block - 1)] * x[1]
            attuale_j_coeff += n_block

            # inserisco il residuo del cerchio: posizione (i)*(dim-1) + 0
            offset = i * (dim_system - 1)
            circle_values[offset + 0] = z2**2 + z1**2
            
            transformed_cycle[i, 0] = z1
            transformed_cycle[i, 1] = z2
            
        return circle_values,transformed_cycle

    # Test the function
    
    
############################### QUESTA CHE SEGUE EST UNICA FUNZIONE DA CHIAMARE, RIASSUME E COMPATTA TUTTO 
    
    
def Approx_Cycle_VDP(grado_diff,theta_rot):
    '''
    I take the csv file of the cycle, the diffeomorphism degree and an angle. Then I obtain a diffeomorphism composed of:
    -translation into the origin
    -normalization
    -approx. to the unit circle with a diff of degree= grado_diff
    -rotation of np.pi/2+theta_rot
    -approx. to the unit circle with a diff of degree= grado_diff
    I return a dictionary with the values/coefficients of those 5 steps.
    Let the final diffeomorphism to be Phi(x), the algebraic approximation of the cycle is obtained as C(x) := Phi_1(x)^2 + Phi_2(x)^2 -1 = 0
    '''
    
    cycle_ridotto= Van_der_Pol_cycle()
    m=[.0 , .0]
    n=[1.0, 1.0]
    
    grado_diff=3
    sol, max_error, constraint_value = Diffeomorphism2Circle(cycle_ridotto, grado_diff)
    print("\n STEP ONE:")
    print("Max error of least squares:", max_error)
    print("Constraint value (should be >= 0.1):", constraint_value) 

    coeff_opt1 = np.array(sol['x'].full()).ravel()
    #print('coeff opt',coeff_opt1)   # [6.41728e-01 9.19861e-01 3.84478e+03 ... ]
    #print(coeff_opt1.shape,'<-coeff vec dim\n') 
    #print("\n SOL ", sol, "\n")

    #below just to save coeffs:


    circle_values,transformed_cycle = check_circle_mapping(cycle_ridotto, coeff_opt1, grado_diff)

    print(f"Maximum value of z1^2 + z2^2: {np.max(circle_values):.6f}")
    print(f"Minimum value of z1^2 + z2^2: {np.min(circle_values):.6f}")

    
    transformed_cycle_yx = np.copy(transformed_cycle)  # that's a rotation of np.pi/2
    transformed_cycle_yx[:, 1] = transformed_cycle[:, 0]
    transformed_cycle_yx[:, 0] = transformed_cycle[:, 1]

    # rotate the transformed cycle by 45 degrees before re-applying the diffeomorphism
    print("Now I rotate the cycle of degrees:", theta_rot/math.pi/180)
    R = np.array([[np.cos(theta_rot), -np.sin(theta_rot)],
                  [np.sin(theta_rot),  np.cos(theta_rot)]])
    # apply rotation: (N x 2) -> rotated (N x 2)
    transformed_cycle_yx = (R @ transformed_cycle_yx.T).T

    # now reapply the approximation to the already transformed (and rotated) cycle
    grado_diff = 3
    sol, max_error, constraint_value = Diffeomorphism2Circle(transformed_cycle_yx, grado_diff)
    print("\n STEP TWO:")
    print("Max error of least squares:", max_error)
    print("Constraint value (should be >= 0.1):", constraint_value) 
    
    coeff_opt2 = np.array(sol['x'].full()).ravel()
    #print('coeff opt',coeff_opt2)   # [6.41728e-01 9.19861e-01 3.84478e+03 ... ]
    #print(coeff_opt2.shape,'<-coeff vec dim\n') 
    #print("\n SOL ", sol, "\n")

    #below just to save coeffs:


    circle_values,transformed_cycle_yx_per2 = check_circle_mapping(transformed_cycle_yx, coeff_opt2, grado_diff)

    print(f"Maximum value of z1^2 + z2^2: {np.max(circle_values):.6f}")
    print(f"Minimum value of z1^2 + z2^2: {np.min(circle_values):.6f}")

    # NOW I WANT TO SAVE IN A STRUCT: m,n, coeff1,theta, coeff2 ... that define the diffeomorphism... and save them in a file diff_cycleh005.mat

    mat_dict = {
        'trans_vec': np.asarray(m).reshape((2,)),               # translation vector (2,)
        'scal_vec': np.asarray(n).reshape((2,)),               # scaling vector (2,)
        'R': np.asarray(R),                             # rotation matrix 2x2
        'coeff_opt1': np.asarray(coeff_opt1),                   # first fit coeff vector
        'coeff_opt2': np.asarray(coeff_opt2),                   # second fit coeff vector
        'grado_diff': np.array(grado_diff).reshape(()),
        'original_filename': np.array('bau', dtype=object)  # saves as string in .mat
    }
    
    return mat_dict
