import numpy as np
from numpy.linalg import pinv
from .def_FBase_cycle import Caduta_gravi, FBase_cycle_var_Slowly,FBase_cycle_var_Faster
import math
from scipy.integrate import solve_ivp

#################### NUOVE #####################################################################################

def Check_Flight_q(xi,q,l):   #check per capire se sto volando o no.. a partire da variabili giunto PRR
    tol=0.01
    if l*(np.cos(q[0]+q[1]) + np.cos(q[0])) < xi-tol:   #puo' essere solo minore o uguale
        #print(l*(np.cos(q[0]+q[1]) + np.cos(q[0])))
        return True  #sto v0lando
    else:
        return False
    
def Check_Flight_xi(h,dx,l):   #check per capire se sto volando o no... dato h e dx
    if math.sqrt(h**2 + dx**2) > 2*l:   
        return True, math.sqrt(4*l**2 - dx**2) -0.001    #ritorno massima altezza possibile, con tol per non andare in singolaritate, tol di 1 mm est ok
    else:
        return False, h  
    
def PRR2RR(q,q_dot,l):   #prendo q di giunto e li riporto a RR equivalente che ha EE nella floating base e assume contatto perfetto in terra
    
    #aus quantities:
    dx=float(l*(np.sin(q[0]+q[1]) + np.sin(q[0])))
    h=float(l*(np.cos(q[0]+q[1]) + np.cos(q[0]))  )
    
    phi=np.atan2(dx,h)
    
    #config conversion ... se my paper
    qs=np.copy(q)
    qs[0]=   np.pi/2 + q[1]/2 + phi
    qs[1]=   -q[1] 
    
    #kin diff conv:
    qs_dot=np.copy(q_dot)  #finish it
    h_dot=l* ( -np.sin(q[0]+q[1])*(q_dot[0] + q_dot[1]) - np.sin(q[0])*q_dot[0] ) 
    
    #print("H is",h)
    #print("dx is ",dx)
    phi_dot=1/(1+(dx/h)**2)*dx*h**(-2)*(-h_dot)  
    
    qs_dot[0]=    q_dot[1]/2 + phi_dot
    qs_dot[1]=   -q_dot[1]
    
    return qs,qs_dot

#e la sua inversa
def RR2PRR(qs,qs_dot,l):   #prendo q di giunto e li riporto a RR equivalente che ha EE nella floating base e assume contatto perfetto in terra
    
    #aus quantities: ... now functions of q_s, so there is sin instead of cosin and viceversa
    h=float(l*(np.sin(qs[0]+qs[1]) + np.sin(qs[0])))
    dx=float(-l*(np.cos(qs[0]+qs[1]) + np.cos(qs[0]))  ) 
    
    phi=np.atan2(dx,h)
    
    #config conversion ... se my paper
    q=np.copy(qs)
    q[0]=   phi + qs[1]/2
    q[1]=   -qs[1]  
    
    #kin diff conv:
    q_dot=np.copy(qs_dot)  #finish it
    xi_dot=Jacobian_RR(qs,l)@qs_dot
    h_dot=xi_dot[1]
    phi_dot=1/(1+(dx/h)**2)*dx/(h**2)*(-h_dot) 

    q_dot[0]=   qs_dot[1]/2  + phi_dot
    q_dot[1]=   -qs_dot[1]
    
    return q,q_dot


def Jacobian_RR(q,l):  # evaluate the geometric jacobian given a certain pose q
    
    J=np.zeros((2,2))
    #jacobian def. for an RR robot
    J[0,:]=[ -l*np.sin(q[0])-l*np.sin(q[0]+q[1]) , -l*np.sin(q[0]+q[1])]
    J[1,:]=[ l*np.cos(q[0])+l*np.cos(q[0]+q[1]), l*np.cos(q[0]+q[1])]
        
    return J

def KinDir_RR(qs,qs_dot,l):  #given the RR joint vel return the floating base vel and pos
    
    #diff:
    J=Jacobian_RR(qs,l)
    xi_dot=J@qs_dot
    h_dot=xi_dot[1]
    
    #pos:
    #print('valore seni:',np.sin(qs[0]+qs[1]),' et ', np.sin(qs[0]))
    h=l*(np.sin(qs[0]+qs[1]) + np.sin(qs[0]))
    #print(h)
    
    return h,h_dot

#ora c'e' da fare funioni inverse, ossia dopo aver trovato modello


def KinInv_RR(h,h_dot,dx,l):  #given the RR joint vel return the floating base vel
    
    #faccio check per vedere se e' realizzabile, senno' realizzo massima estensione
    volo,h_max=Check_Flight_xi(h,dx,l)
    if volo:
        print('stavo volando quindi saturo a h_max=',h_max)
        h=h_max
    
    #CINEMATICA
    qs=np.zeros(2)
    #conti si rifanno a approccio alla Pieper del Gabbo... alla fine e' trigonometria eh
    dx=-dx   #tengo dx vecchio ( e ricorda che qui e' cambiato di segno)... perche' qui e' pos guida rispetto a base RR !!!
    d=math.sqrt(h**2 + dx**2)
    D=(d**2 -2*l**2)/(2*l**2)  #dato che d al massimo e' 2l, D<1 sempre 
    
    qs[1]=np.atan2(-math.sqrt(1-D**2),D)  #sarebbe q3 nel quaderno ... e scelgo ginocchio alto, o basso? (con - e' basso)
    
    '''   #chat dice questa ma non funge comunquemente
    S_q0=( l*h + l*h*np.cos(qs[1]) - l*dx*np.sin(qs[1]) ) / ( 2*l**2 + 2*l**2*np.cos(qs[1]) )
    C_q0= ( l*dx + l*dx*np.cos(qs[1]) - l*h*np.sin(qs[1]) ) / ( 2*l**2 + 2*l**2*np.cos(qs[1]) )
    
    qs[0]=np.atan2(S_q0,C_q0)  #sarebbe q2 nel quaderno
    '''
    
    phi = math.atan2(h, dx)  # angle to the target point
    beta = math.atan2(l * math.sin(qs[1]), l + l * math.cos(qs[1]))  # triangle interior angle
    qs[0] = phi - beta
    

    #CINEMATICA DIFFERENZIALE:    ...trovo Jacobiano ed est banda
    qs_dot=np.zeros(2)
    
    xi_dot=np.array([0,h_dot])  #just vertical movement  ... that's the reason why I use RR instead of PRR (I think and hope)
    J=Jacobian_RR(qs,l)
    qs_dot=np.linalg.pinv(J)@xi_dot  #se la chiapi la chiappi
    
    return qs, qs_dot

def ModelPrediction_stance(xi,xi_dot,h,mu,Ts,l):  #applico un passo Ts del mio modello di Van der Pol per saltare h
    
    #VA TRASLATO IN XI=0.4 !!
    m=1.75
    X0=[xi-2*l, xi_dot]
    t_span = (0, Ts)
    t_eval = [Ts]
    #print('CI:', X0)
    #sol = solve_ivp(FBase_cycle_var, t_span, X0, args=(h,m,), t_eval=t_eval) 
    sol = solve_ivp(FBase_cycle_var_Faster, t_span, X0, args=(h,m,mu,), t_eval=t_eval) 
    rclpy.logging.get_logger('rclpy.node').info(f"BAU BAU")
    #print('sol ivp:', sol.y)
    sol_detrasl=np.copy(sol.y)
    sol_detrasl[0]=sol.y[0]+2*l
    return sol_detrasl[0],sol_detrasl[1]   #questa sara' posizione desidearata all'EE (floating base)

def ModelPrediction_flight(xi,xi_dot,Ts,l):  #serve solo per simulazione, non per generare i riferimenti
    
    m=1.75*3
    X0=[xi-2*l, xi_dot]  #qui non e' necessario traslare, ma vabbe
    t_span = (0, Ts)
    t_eval = [Ts]
    sol = solve_ivp(Caduta_gravi, t_span, X0, args=(m,), t_eval=t_eval) 
    
    sol_detrasl=np.copy(sol.y)
    sol_detrasl[0]=sol.y[0]+2*l
    return sol_detrasl[0],sol_detrasl[1]   #questa sara' posizione desidearata all'EE (floating base)
    
    
def Reference_Flight(h_att,l):   # h e' l'LTEZZA A CUI SI VUOLE ATTERRARE -  ritorna q_des e q_dot_des (il secondo nullo)
    tol_l=0.5  # percentuale di l minima da avere come h all'atteraggio
    tol_u=0.04  # at leat 4 centimeters less than the max height 2*l has to be chosen
    if h_att>2*l-tol_u:
        h_att=2*l-tol_u
        print('Landing height saturated to 2*l-',tol_u,'=',h_att)
    elif h_att<l*tol_l:
        h_att=l*tol_l
        print('Landing height saturated to l*',tol_l,'=',h_att)
        
    phi=np.arccos(h_att/2/l)  #cosi e' gomito alto o basso?
    #q_des_wrapped=KF.WrapToPi(q_des)
    return np.array([phi, -2*phi]), np.array([0.0, 0.0])   #this allows to stay in the guide verticl and land whit h_att -  SIAMO IN PRR !!!


def evaluate_Kp(h_dot):  #sarebe da trovare in funzione di l, h_att e h, ma vabbe' per ora
    Kh=5
    Kl=0.5
    xi_dot_h=0
    xi_dot_l=-2.55
    
    A=(xi_dot_h+xi_dot_l)/2   #medium point
    B=12/(xi_dot_h-xi_dot_l)  #ausiliar variable... its meaning is that  e^(-6) is almost 0 and e^6 is almost inf
    K= Kl + Kh/(1+math.e**(-B*(h_dot-A)))       #sigmoide fatta per avere Kl in xi_dot bassa e Kh in xi_dot>0, ossia quanto si atterra e parte rispettivamente
    
    return K


def evaluate_Kd(h_dot):  #sarebe da trovare in funzione di l, h_att e h, ma vabbe' per ora
    #modificare i valori qui
    Kh=5
    Kl=0.5
    #fino a qui
    
    xi_dot_h=0
    xi_dot_l=-2.55
    
    A=(xi_dot_h+xi_dot_l)/2   #medium point
    B=12/(xi_dot_h-xi_dot_l)  #ausiliar variable... its meaning is that  e^(-6) is almost 0 and e^6 is almost inf
    K= Kl + Kh/(1+math.e**(-B*(h_dot-A)))       #sigmoide fatta per avere Kl in xi_dot bassa e Kh in xi_dot>0, ossia quanto si atterra e parte rispettivamente
    
    return K

#funzione per controllare se wrap to PI e' il porblema
def WrapToPi(theta):
    return (theta + math.pi) % (2*math.pi) - math.pi

#################### VECCHIE #######################################################################################

'''

#Has always to be multiplied to [q1 q2]'
def Jacobian(q,l,phase):  # evaluate the geometric jacobian given a certain pose q
    
    J=np.zeros((2,2))
    q_aus=np.copy(q)
    
    #during stance phase the EE is the floating base. So, here q_0 is the q_1 in the robot.
    if phase=='stance':
        q_aus[0]=q_aus[1]
        q_aus[1]=q[0]  #may exists a function swap, pazienza
    elif phase!='flight':
        print('INVALID PHASE')
        return J
    
    #jacobian def. for an RR robot
    J[0,:]=[ -l*np.sin(q_aus[0])-l*np.sin(q_aus[0]+q_aus[1]) , -l*np.sin(q_aus[0]+q_aus[1])]
    J[1,:]=[ l*np.cos(q_aus[0])+l*np.cos(q_aus[0]+q_aus[1]), l*np.cos(q_aus[0]+q_aus[1])]
    
    #reswap the jacobian
    if phase=='stance':
        aus=np.copy(J[:,0])
        J[:,0]=J[:,1]
        J[:,1]=aus  #may exists a function swap, pazienza
        
    return J

def Rot_S2F(xi_dot): #return the transformation matrix between stance sdr(the fixed one) to the flight one
    
    theta=math.pi
    R = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta),  np.cos(theta)]
    ])
    return R



def Diff_Kinematic_INV_stance(xi_dot,q,l):   #when fliying - given the pose q, find the q_dot to obtain a certain velocity at the EE, i.e., the foot pos relatively to the folating base
    
    J=Jacobian(q,l,"stance")
    q_dot=pinv(J)*xi_dot  #tenere SDR per avere y>0 anche durante il volo con gambetta verso il basso
    
    return q_dot

def Diff_Kinematic_INV_flight(xi_dot,q,l):   #when fliying - given the pose q, find the q_dot to obtain a certain velocity at the EE, i.e., the foot pos relatively to the folating base
    
    J=Jacobian(q,l,"flight")
    q_dot=pinv(J)*xi_dot  #tenere SDR per avere y>0 anche durante il volo con gambetta verso il basso
    
    return q_dot


def Kinematic_INV_stance(xi, l):  #the real parameter is the height 
    return 0


def Kinematic_INV_flight(xi, l):  #the EE is different
    return 0



'''