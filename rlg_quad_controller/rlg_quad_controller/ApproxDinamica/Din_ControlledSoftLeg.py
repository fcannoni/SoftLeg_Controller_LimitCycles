import pinocchio as pin
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory
from rlg_quad_controller.utils import kinematic_functions as KF
from rlg_quad_controller.utils import carrotchain_cycle_reference as CCR
import math

#i will use those jacobian, defined with an offset of pi/2 with respect to the urdf
def Jacobian(q,l):  # it evaluates the geometric jacobian with respect to the FOOT 
    
    q0_aus= q[0]+np.pi/2  #perche questo Jacobiano è nelle coordinate del mio modello, nell'urdf c'è offset che qui elimino
    
    J=np.zeros((2,3))
    #jacobian def. for an RR robot
    J[0,:]=[ 0, l*np.cos(q0_aus)+l*np.cos(q0_aus+q[1]), l*np.cos(q0_aus+q[1])]
    J[1,:]=[ 1, l*np.sin(q0_aus)+l*np.sin(q0_aus+q[1]) , l*np.sin(q0_aus+q[1]) ]
    return J


def Jacobian_dot(q,v,l):  # it evaluates the geometric jacobian with respect to the FOOT 
    
    q0_aus= q[0]+np.pi/2#perche questo Jacobiano è nelle coordinate del mio modello, nell'urdf c'è offset che qui elimino
    
    J=np.zeros((2,3))
    #jacobian def. for an RR robot
    J[0,:]=[ 0, -l*np.sin(q0_aus)*v[0] + -l*np.sin(q0_aus+q[1])*(v[0]+v[1]), -l*np.sin(q0_aus+q[1])*(v[0]+v[1])]
    J[1,:]=[ 0, l*np.cos(q0_aus)*v[0] + l*np.cos(q0_aus+q[1])*(v[0]+v[1]) , l*np.cos(q0_aus+q[1])*(v[0]+v[1]) ]
    return J


def Take_Xiddot_Softleg_PC(xi,xi_dot,cycle,Kp_gain,Kd_gain,h_landing,dx,l,Ts):
    
    q_RR,q_dot_RR=KF.KinInv_RR(xi, xi_dot,dx,l)  #uso il dx precedente
    q_PRR,q_dot_PRR=KF.RR2PRR(q_RR,q_dot_RR,l)
    q_PRR[0]=q_PRR[0]-np.pi/2  #il resto e' uguale se non sbaglio, qui offset

    q =  np.concatenate([ np.array([xi]), q_PRR.T])
    v = np.concatenate([ np.array([xi_dot]) , q_dot_PRR])
    #print('configurazione: ',q,v)
    
    xi_ddot=0.0  #inizializzo
    
    if (xi_dot<0 and xi>h_landing) or (xi_dot>=0 and xi>math.sqrt(dx**2 + 4*l**2)):  # I am fliyng
        m=4.75 #mass of the soft leg ...if I remember correctly
        xi_ddot= -9.81  # here I assume a perfect free fall
    else:
        
        # Loading the robot MODEL from URDF
        urdf_path = os.path.join(get_package_share_directory('softleg_description'),'urdf','softlegisaacFC.urdf')
        
        model = pin.buildModelFromUrdf(urdf_path)
        data = model.createData()

        # Evaluate the DYNAMICS MATRICES:
        pin.computeAllTerms(model, data, q, v)
        # and save them in variables with more friendly names
        M = data.M  # Matrice d'inerzia
        C = pin.computeCoriolisMatrix(model, data, q, v)  # Matrice di Coriolis
        g = data.g  # Vettore di gravità

        ## Evaluate the TORQUES according to the carrot chain reference and the PD gains
        # Use numpy arrays for gains (2x2)
        Kp = np.array([[Kp_gain, 0.0], [0.0, Kp_gain]])
        Kd = np.array([[Kd_gain, 0.0], [0.0, Kd_gain]])

        # the reference is given by the carrot chain controller (base included at index 0)
        q_ = np.array([xi, q_PRR[0]+np.pi/2, q_PRR[1]])
        X = np.array([q_[0], v[0], q_[1], v[1], q_[2], v[2]])
        q_des, q_dot_des = CCR.CarrotCycle_Reference(X, cycle, h_landing, l, Ts)
        q_des[0] = q_des[0] - np.pi/2

        # Extract joint-only targets (skip the base/guide at index 0)
        q_des_joints = np.asarray(q_des[1:])
        q_dot_des_joints = np.asarray(q_dot_des[1:])

        # compute joint torques (result will be shape (2,))
        tau = Kp.dot(q_des_joints - q_PRR) + Kd.dot(q_dot_des_joints - q_dot_PRR)
        tau = np.asarray(tau).reshape(-1)

        #we consider saturation
        max_tau = 15.0  #as Lorenzone said
        # keep the user's requested saturation operations unchanged
        tau[0]=min(np.array([tau[0],max_tau]))
        tau[1]=min(np.array([tau[1],max_tau]))
        
        # Selection matrix as numpy array (3 rows for full dof, 2 columns for actuated joints)
        S = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  #first joint has no actuation

        #finding the geom. jacobian since th PC CONSTRAINT is J * qddot = -J̇ * qdot: 
        J = Jacobian(q_PRR,l)
        dJ = Jacobian_dot(q_PRR,q_dot_PRR,l)
        JdotV = dJ @ v
        # Build the system associated with the perfect contact assumptions:
        # | M    J.T | | qddot | = | -C*v - g |
        # | J     0  | |  f   |   | -JdotV   |
        coeff_matrix = np.block([[M, J.T], [J, np.zeros((2,2))]])
        rhs = np.concatenate([-C@v + g  + S@tau.T, -JdotV])

        # here we SOLVE the system and take the first argument, i.i, just the acc. of the floating base
        solution = np.linalg.solve(coeff_matrix, rhs)
        xi_ddot = solution[0]
        
        
        
    return xi_dot, xi_ddot#, q_PRR, q_dot_PRR, q_des, q_dot_des



## ANOTHER ONE FOR THE SIMULATION:

def Take_Xiddot_Softleg_PC_t(t,X,cycle,Kp_gain,Kd_gain,h_landing,dx,l,Ts):
    
    xi=X[0]
    xi_dot=X[1]
    
    q_RR,q_dot_RR=KF.KinInv_RR(xi, xi_dot,dx,l)  #uso il dx precedente
    q_PRR,q_dot_PRR=KF.RR2PRR(q_RR,q_dot_RR,l)
    q_PRR[0]=q_PRR[0]-np.pi/2  #il resto e' uguale se non sbaglio, qui offset

    q =  np.concatenate([ np.array([xi]), q_PRR.T])
    v = np.concatenate([ np.array([xi_dot]) , q_dot_PRR])
    #print('configurazione: ',q,v)
    
    xi_ddot=0.0  #inizializzo
    
    if (xi_dot<0 and xi>h_landing) or (xi_dot>=0 and xi>math.sqrt(dx**2 + 4*l**2)):  # I am fliyng
        m=4.75 #mass of the soft leg ...if I remember correctly
        xi_ddot= -9.81  # here I assume a perfect free fall
    else:
        
        # Loading the robot MODEL from URDF
        urdf_path = os.path.join(get_package_share_directory('softleg_description'),'urdf','softlegisaacFC.urdf')
        
        model = pin.buildModelFromUrdf(urdf_path)
        data = model.createData()

        # Evaluate the DYNAMICS MATRICES:
        pin.computeAllTerms(model, data, q, v)
        # and save them in variables with more friendly names
        M = data.M  # Matrice d'inerzia
        C = pin.computeCoriolisMatrix(model, data, q, v)  # Matrice di Coriolis
        g = data.g  # Vettore di gravità

        ## Evaluate the TORQUES according to the carrot chain reference and the PD gains
        # Use numpy arrays for gains (2x2)
        Kp = np.array([[Kp_gain, 0.0], [0.0, Kp_gain]])
        Kd = np.array([[Kd_gain, 0.0], [0.0, Kd_gain]])

        # the reference is given by the carrot chain controller (base included at index 0)
        q_ = np.array([xi, q_PRR[0]+np.pi/2, q_PRR[1]])
        X = np.array([q_[0], v[0], q_[1], v[1], q_[2], v[2]])
        q_des, q_dot_des = CCR.CarrotCycle_Reference(X, cycle, h_landing, l, Ts)
        q_des[0] = q_des[0] - np.pi/2

        # Extract joint-only targets (skip the base/guide at index 0)
        q_des_joints = np.asarray(q_des[1:])
        q_dot_des_joints = np.asarray(q_dot_des[1:])

        # compute joint torques (result will be shape (2,))
        tau = Kp.dot(q_des_joints - q_PRR) + Kd.dot(q_dot_des_joints - q_dot_PRR)
        tau = np.asarray(tau).reshape(-1)

        #we consider saturation
        max_tau = 15.0  #as Lorenzone said
        # keep the user's requested saturation operations unchanged
        tau[0]=min(np.array([tau[0],max_tau]))
        tau[1]=min(np.array([tau[1],max_tau]))
        
        # Selection matrix as numpy array (3 rows for full dof, 2 columns for actuated joints)
        S = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  #first joint has no actuation

        #finding the geom. jacobian since th PC CONSTRAINT is J * qddot = -J̇ * qdot: 
        J = Jacobian(q_PRR,l)
        dJ = Jacobian_dot(q_PRR,q_dot_PRR,l)
        JdotV = dJ @ v
        # Build the system associated with the perfect contact assumptions:
        # | M    J.T | | qddot | = | -C*v - g |
        # | J     0  | |  f   |   | -JdotV   |
        coeff_matrix = np.block([[M, J.T], [J, np.zeros((2,2))]])
        rhs = np.concatenate([-C@v + g  + S@tau.T, -JdotV])

        # here we SOLVE the system and take the first argument, i.i, just the acc. of the floating base
        solution = np.linalg.solve(coeff_matrix, rhs)
        xi_ddot = solution[0]
        
        
        
    return xi_dot, xi_ddot#, q_PRR, q_dot_PRR, q_des, q_dot_des
