
from scipy.integrate import solve_ivp
import numpy as np
from Din_ControlledSoftLeg import Take_Xiddot_Softleg_PC_t, Take_Xiddot_Softleg_PC_t_NEW
import os
import csv
from scipy.io import savemat, loadmat

if __name__ == "__main__":
    
    #def the cycle used in the carrot chain control:
    
    STANCE_CYCLE_csv='CYCLE_STANCE_hi025mu1f500hj005hl03dxi005dxl005.csv'
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, STANCE_CYCLE_csv)
    cycle_list = []
    with open(file_path , newline='') as f_prr:  #parametri dell'esperimento sono i valori nel nome del csv
        reader_prr = csv.reader(f_prr)
        headers = next(reader_prr)  # salta l’intestazione
        for row in reader_prr:
            # row è [q1, q2]
            xi,xi_dot = row
            cycle_list.append([float(xi), float(xi_dot)])   
    stance_cycle=np.array(cycle_list)
    
    #def the other parameters:
    
    Kp_gain=0.5
    Kd_gain=0.0
    h_landing=0.3
    dx=0.05
    l=0.19
    Ts=1/350
    
    #defining the simulatione timestep
    
    t_span = (0, 4)
    t_eval = np.arange(*t_span, 0.0001)
    
    x0=x=np.array([0.1541, 0.0])  #this is
    x0=x=np.array([0.1, 0.])  #this is
    sol = solve_ivp(Take_Xiddot_Softleg_PC_t, t_span, x0, args=(stance_cycle,Kp_gain,Kd_gain,h_landing,dx,l,Ts), t_eval=t_eval, method="RK45")
    
    #save the sol, because here mathplotlib does not work
    
    #file_name="ControlledLeg_sim.mat"
    mat_filename = os.path.join(current_dir, file_name)
    #savemat(mat_filename, sol)
    savemat(mat_filename, {'y': sol.y, 't': sol.t})
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    #################### ora la nuova:
    print("NOW THE NEW ONE")
    base_path = os.path.dirname(__file__)  
    file_path = os.path.join(base_path, 'utils', 'CicloLimite1.mat')
    
    loaded_data = loadmat(file_path)
    
    Ts=loaded_data['Ts']
    l=0.19
    h_landing= 2*l
    dx = loaded_data['dx']  # this is the cycle in the entire state space
    loaded_cycle = loaded_data['cycle']  # this is the cycle in the entire state space

    X0=[loaded_cycle[0,0], loaded_cycle[0,3]]  #I start exactly on the cycle
    
    Kd_matrix = np.array([[100.0, 0.0], [0.0, 7.0]])
    Kp_matrix = np.array([[3.0, 0.0], [0.0, 0.17]])
    
    sol = solve_ivp(Take_Xiddot_Softleg_PC_t_NEW, t_span, x0, args=(stance_cycle,Kp_gain,Kd_gain,h_landing,dx,l,Ts), t_eval=t_eval, method="RK45")
    
    #save the sol, because here mathplotlib does not work
    
    file_name="ControlledLeg_sim.mat"
    mat_filename = os.path.join(current_dir, file_name)
    #savemat(mat_filename, sol)
    savemat(mat_filename, {'y': sol.y, 't': sol.t})