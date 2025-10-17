import pinocchio as pin
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory
from rlg_quad_controller.utils import kinematic_functions as KF
from rlg_quad_controller.utils import carrotchain_cycle_reference as CCR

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


######### qui comincia il vero MAIN STREAM

# DEFINIAMO I PARAMETRI DEL SALTO:
l=0.19 #è la lunghezza del link
dx=0.05 # è la distanza dalla guida che manteniamo sempre
h_landing=0.3
cycle=np.array([1.0, 1.0])  #qui devi mettere un CSV !!


#STATO DELLA GUIDA:
xi=0.25  #posizione verticale
xi_dot=.1  #velocita verticale
# LA CONFIGURAZIONE me la calcolo con la cinematica inversa dallo stato della guida:
q_RR,q_dot_RR=KF.KinInv_RR(xi, xi_dot,dx,l)  #uso il dx precedente
q_PRR,q_dot_PRR=KF.RR2PRR(q_RR,q_dot_RR,l)
q_PRR[0]=q_PRR[0]-np.pi/2  #il resto e' uguale se non sbaglio, qui offset

q =  np.concatenate([ np.array([xi]), q_PRR.T])
v = np.concatenate([ np.array([xi_dot]) , q_dot_PRR])
print('configurazione: ',q,v)

#dividi per prima cosa parte di volo e non:  .... TO DO... se volo no contatto
volo=KF.Check_Flight_q(xi,np.array([q_PRR[0]+np.pi/2, q_PRR[1]]),l) #qui uso PRR mio

#print("VOLO -",volo, "; con -",np.array([q_PRR[0]+np.pi/2, q_PRR[1]]),xi)


#np.set_printoptions(precision=7, suppress=True)  #per visualizzare meglio le matrici

# Path to your URDF
urdf_path = "/path/to/your_robot.urdf"

# Path to the URDF directory (usually the ROS package path or folder with meshes)
model_path = "/path/to/urdf_directory"


model_path=get_package_share_directory('softleg_description')
urdf_path = os.path.join(get_package_share_directory('softleg_description'),'urdf','softlegisaacFC.urdf')

#print(model_path,"\n",urdf_path)

#quetsa parte non funge:
# Load the robot model
model = pin.buildModelFromUrdf(urdf_path)
data = model.createData()

# Definisci la configurazione (q) e velocità (v) del robot
nq = model.nq  # Dimensione del vettore delle configurazioni
nv = model.nv  # Dimensione del vettore delle velocità


# Calcola le matrici della dinamica
pin.computeAllTerms(model, data, q, v)

# Ora puoi accedere alle matrici:
M = data.M  # Matrice d'inerzia
C = pin.computeCoriolisMatrix(model, data, q, v)  # Matrice di Coriolis
g = data.g  # Vettore di gravità

'''
print("Matrice d'inerzia M:")
print(M)
print("\nMatrice di Coriolis C:")
print(C)
print("\nVettore di gravità g:")
print(g)
'''


# calcolo jacobiano cosi perche copylot non ci prende niente
J = Jacobian(q_PRR,l)
#print('\nJacobiano rispetto al frame:\n',J)

# Assumiamo contatto perfetto (velocità e accelerazione del punto di contatto = 0)
# La Jacobiana geometrica è J, quindi il vincolo è: J * qddot = -J̇ * qdot
# Calcoliamo J̇ * qdot
dJ = Jacobian_dot(q_PRR,q_dot_PRR,l)
JdotV = dJ @ v

## QUI BISOGNA VALUTARE LA COPPIA APPLICATA AI GIUNTI:
tau = np.array([0.0, 0.0])  # inizializzo
# Use numpy arrays for gains (2x2) and make them diagonal by default
Kp = np.array([[1.0, 0.0], [0.0, 1.0]])  # position gains for the 2 joints
Kd = np.array([[1.0, 0.0], [0.0, 1.0]])  # derivative gains for the 2 joints

#Si deve considerare il carrot chain:
Ts=0.01  # seve solo quando si vola, tutto ok
q_=np.array([xi, q_PRR[0]+np.pi/2, q_PRR[1]])
X=np.array([q_[0], v[0],q_[1],v[1],q_[2],v[2]])
q_des,q_dot_des=CCR.CarrotCycle_Reference(X,cycle,h_landing,l,Ts)
q_des[0] = q_des[0] - np.pi/2

# q_des and q_dot_des include the base/guide component at index 0; the joint targets are the remaining two entries
q_des_joints = np.asarray(q_des[1:])
q_dot_des_joints = np.asarray(q_dot_des[1:])

# compute joint torques (result will be shape (2,))
tau = Kp.dot(q_des_joints - q_PRR) + Kd.dot(q_dot_des_joints - q_dot_PRR)
tau = np.asarray(tau).reshape(-1)  # ensure 1D array of length 2
print('\nCoppia applicata ai giunti: ', tau)

# Selection matrix as numpy array (3 rows for full dof, 2 columns for actuated joints)
S = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  #questo seleziona le DOF che hanno attuatore, qui sono 2

# Sistema della forma:
# | M    J.T | | qddot | = | -C*v - g |
# | J     0  | |  f   |   | -JdotV   |


# Costruiamo la matrice dei coefficienti e il vettore dei termini noti

coeff_matrix = np.block([[M, J.T],[J, np.zeros((2,2))]])

print(C@v," 1)\n")
print(S@tau.T," 2)\n")
print(-JdotV," 3)\n")
print(g," 3b)\n")
print((-C@v).T - g  + S@tau,"4)")


rhs = np.concatenate([-C@v - g  + S@tau.T, -JdotV])

eig,evec=np.linalg.eig(coeff_matrix)
print('\ncoeff_matrix:\n',coeff_matrix,'\n con autovalori: ',eig)




# Risolviamo il sistema
solution = np.linalg.solve(coeff_matrix, rhs)

# Estraiamo le accelerazioni e le forze di contatto
qddot = solution[:nv]
contact_forces = solution[nv:]

print("\nAccelerazioni ai giunti:")
print(qddot)
print("\nForze di contatto:")
print(contact_forces)



