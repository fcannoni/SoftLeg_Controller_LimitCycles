import numpy as np
import rclpy
from numpy.linalg import pinv
from .def_FBase_cycle import FBase_cycle, FBase_cycle_var
import math

from . import kinematic_functions as KF  #queste sono da valutare


#poi qui mancano publisher e listener, ma intanto qui si fanno i calcoli

def Cycle_Reference(X,h_jump,mu,h_landing,dx_landing,l,Ts):   #stato X deve essere: [h, h_dot, q1, q1_dot, q2, q2_dot]... in ingresso vanno le loro misure
    
    #estraggo componenti:... qui chiaramente le q sono in PRR
    q=X[[2,4]]
    q_dot=X[[3,5]]
    h=X[0]
    h_dot=X[1]
    
    q_des=np.copy(q)
    q_dot_des=np.copy(q_dot)
    
    volo=KF.Check_Flight_q(h,q,l)
    
    if volo:
        #ora tterro con certa dx:
        ''' 
        aus=KF.Reference_Flight(h_landing,l)
        q_des=-aus[0]
        q_dot_des=-aus[1]
        '''
        q_RRdes,q_dot_RRdes=KF.KinInv_RR(h_landing,0.0,dx_landing,l)  #uso il dx precedente
        #e mi riporto al PRR, che est lo standard
        q_des,q_dot_des=KF.RR2PRR(q_RRdes,q_dot_RRdes,l)
        
    else:  #qui vale modello RR per fare cinematica...usa contatto perfetto
       # rclpy.logging.get_logger('rclpy.node').info(f"NO")
        q_RRi, q_RRi_dot=KF.PRR2RR(q, q_dot,l)  
        #rivaluto xi e xi_dot, anche se dovrei poterle misurare:
        xi_i, xi_i_dot=KF.KinDir_RR(q_RRi, q_RRi_dot,l)
        #e prendo la media delle due come la effettiva:   ... e' come predizione piu misura, forse si puo fare meglio
        h_med=(xi_i + h)/2
        h_dot_med=(xi_i_dot + h_dot)/2
        
        #quindi valuto anche dx ... uso i valori PRR (tanto ugualem est)
        dx=l*(np.sin(q[0]+q[1]) + np.sin(q[0]))

        #trovo riferimento per floating base:
        aus_xi, aus_xidot=KF.ModelPrediction_stance(h,h_dot,h_jump,mu,Ts,l)  #scegleiere se valutare con misure h, con valutazioni xi o combinazioni delle due
        xi_des, xi_dot_des=aus_xi[0], aus_xidot[0]  # questo per avere float e non un vettore
        rclpy.logging.get_logger('rclpy.node').info(f"EE des A:{[aus_xi, aus_xidot]}")
        rclpy.logging.get_logger('rclpy.node').info(f"EE des B:{[xi_des, xi_dot_des]}")
        rclpy.logging.get_logger('rclpy.node').info(f"EE attuale:{[h,h_dot]}")
        rclpy.logging.get_logger('rclpy.node').info(f"mu:{mu}, h_jump:{h_jump}, Ts:{Ts}, l:{l}")
        
        #quindi valuto valori di giunto desiderati, passando prima per l'RR
        q_RRdes,q_dot_RRdes=KF.KinInv_RR(xi_des, xi_dot_des,dx,l)  #uso il dx precedente
        #e mi riporto al PRR, che est lo standard
        q_des,q_dot_des=KF.RR2PRR(q_RRdes,q_dot_RRdes,l)
        
    #aggiungo pezzo qui perche nonsi usa DH, ci dovrebbe essere offset di pi/2 nell'anca
    q_des[0]=q_des[0]-np.pi/2  #il resto e' uguale se non sbaglio
    #quindi wrap2pi, anche se secondo me non dovrebbe servire
    
    #questo di prova:
    #q_des=np.array([0., -np.pi/2])
    #q_dot_des=np.array([0., 0.])
    
    #q_des_wrapped=KF.WrapToPi(q_des)
    
        
    return q_des, q_dot_des   #ora rimettiamo le non wrappate