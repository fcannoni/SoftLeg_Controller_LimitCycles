import numpy as np
import rclpy
from numpy.linalg import pinv
from .def_FBase_cycle import FBase_cycle, FBase_cycle_var
import math

from . import kinematic_functions as KF  #queste sono da valutare


#poi qui mancano publisher e listener, ma intanto qui si fanno i calcoli

def CarrotCycle_Reference(X,cycle,h_landing,l,Ts):   #stato X deve essere: [h, h_dot, q1, q1_dot, q2, q2_dot]... in ingresso vanno le loro misure

    #estraggo componenti:... qui chiaramente le q sono in PRR
    q=X[[2,4]]
    q_dot=X[[3,5]]
    h=X[0]
    h_dot=X[1]
    
    q_des=np.copy(q)
    q_dot_des=np.copy(q_dot)
    
    volo=KF.Check_Flight_q(h,q,l)
    #print("VOLO2 -",volo, "; con -",q,h)
    
    if volo:
        '''
        dx_att=0.05
        q_RRdes,q_dot_RRdes=KF.KinInv_RR(h_landing, 0.0,dx_att,l)  #uso il dx precedente
        #e mi riporto al PRR, che est lo standard
        q_des,q_dot_des=KF.RR2PRR(q_RRdes,q_dot_RRdes,l)
        '''

        # questa nuova versione con riferimenti interpolati linearmente
        dx_att=0.05
        q_des,q_dot_des= KF.Reference_Flight_new( h_landing,dx_att, h,h_dot,q,q_dot,l,Ts)  #the real parameter is the height 


        
        
    else:  #qui vale modello RR per fare cinematica...usa contatto perfetto
        
        #questa della media la lascio perhce' qualisy est more lento
        q_RRi, q_RRi_dot=KF.PRR2RR(q, q_dot,l)  
        #rivaluto xi e xi_dot, anche se dovrei poterle misurare:
        xi_i, xi_i_dot=KF.KinDir_RR(q_RRi, q_RRi_dot,l)
        #e prendo la media delle due come la effettiva:   ... e' come predizione piu misura, forse si puo fare meglio
        h_med=(xi_i + h)/2
        h_dot_med=(xi_i_dot + h_dot)/2
        
        #print(f"diff tra xi misurata e ricavata={[xi_i-h, xi_i_dot-h_dot]}")   # per riprova chje strasformazioni funzionino, e' OK
        
        #quindi valuto anche dx ... uso i valori PRR (tanto ugualem est)
        dx=l*(np.sin(q[0]+q[1]) + np.sin(q[0]))
        xi_des, xi_dot_des=KF.CarrotFollowing(cycle, np.array([h, h_dot]), l, dx )  # qui il dx e' quello vero eh, attenzione
        
        #quindi valuto valori di giunto desiderati, passando prima per l'RR
        
        q_RRdes,q_dot_RRdes=KF.KinInv_RR(xi_des, xi_dot_des,dx,l)  #uso il dx precedente
        #e mi riporto al PRR, che est lo standard
        q_des,q_dot_des=KF.RR2PRR(q_RRdes,q_dot_RRdes,l)
        
        ###################### facciamo riprova per capire se riferimenti sono davvero buoni:
        #xides9, xidotdes9=KF.KinDir_RR(q_RRdes,q_dot_RRdes,l)
        #e prendo la media delle due come la effettiva:   ... e' come predizione piu misura, forse si puo fare meglio
        #print(f"diff tra xi DES misurata e ricavata={[xides9 - xi_des, xidotdes9 -xi_dot_des]}")   # OK ANCHE QUI
        
    return q_des, q_dot_des