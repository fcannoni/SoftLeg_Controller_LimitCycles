import rclpy
import numpy as np
import yaml
from rclpy.node import Node
from pi3hat_moteus_int_msgs.msg import JointsCommand, JointsStates, PacketPass
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Twist, Point
import time
from std_msgs.msg import Float64MultiArray, MultiArrayDimension, Float64

from .utils.cycle_reference import Cycle_Reference   # AAGIUNTO questo e' mio controllore
from .utils.kinematic_functions import Reference_Flight   # AAGIUNTO questo e' mio controllore
from .utils import kinematic_functions as KF
from scipy.io import loadmat, savemat

#altri due import per leggere i csv
import csv
import os  #questo per trovare percorso dei file, perche' lo perdo

#cycle reference fa predizione online, qui invece uso la traiettoria in cui la predizione e' fatta a monte... e' come se predicessi dalle CI cosa devo fare in tuto l'arco di tempo

"""
This node subscribes to the joint states topics, and publishes the target joint positions.

joint_pos  ---> | LimitCycle controller | ---> joint_target_pos --> PD contr 

"""

class LimitCycleController(Node):
    def __init__(self, cycle, Ts):
        super().__init__('limitcycle_controller')
        self.time_init = time.time()
        self.cycle = cycle
        self.Ts = Ts
        self.rate     = 1/self.Ts
        self.q_init=self.cycle[0,1:3].tolist()  #initial position from cycle, if we want to make easy things
        self.q_dot_init=self.cycle[0,4:6].tolist()
        t = rclpy.clock.Clock().now()
        self.prev_timestamp = t.nanoseconds / 1e9

        
        '''
        #here the references to follow are prepared:
        self.q_des = self.cycle[:,1:3].tolist()
        self.q_dot_des = self.cycle[:,3:5].tolist()
        
        for i in range(njumps-1):  #aggiungo altri cicli per fare piu' salti
            self.q_des += self.cycle[:,1:3].tolist()
            self.q_dot_des += self.cycle[:,3:5].tolist()
        '''
        


        ###### prendiamo parametri necessari:
        self.declare_parameter('joint_state_topic', "/joint_states")  #qui leggo gli stati
        self.declare_parameter('joint_target_pos_topic', "/PD_control/command")  #qui pubblico gli stati desiderati
        self.declare_parameter('cmd_height_topic', "/cmd_height")  #anche questo forse non serve
        self.declare_parameter('rate', 350.00)
        self.declare_parameter('simulation', False)
        #self.declare_parameter('use_sim_time', False)  #questo non cpaisco a cosa serva
        self.declare_parameter('h_jump', 0.05)
        self.declare_parameter('CI_dichiarate', False)
        self.declare_parameter('h_landing', 0.30)
        self.declare_parameter('dx_landing', 0.03)
        self.declare_parameter('link_length', 0.20)  #link length ... perhaps it is 0.19, to check
        self.declare_parameter('mu', 2.0)  #link length ... perhaps it is 0.19, to check
        self.declare_parameter('h_homing', 0.1)
        self.declare_parameter('dx_homing', 0.0)
        self.declare_parameter('h_init', 0.35)
        self.declare_parameter('T_homing', 3.0)  #link length ... perhaps it is 0.19, to check
        self.declare_parameter('T_init', 0.3)  #link length ... perhaps it is 0.19, to check
        self.declare_parameter('sim_fake_control', False)    #qui c'e' anche da modificare l'urdf coerenemente !
        self.declare_parameter('Fixed_Cart', False)  # if I want to debug the controller with cart fixed
        self.Fixed_Cart = self.get_parameter('Fixed_Cart').get_parameter_value().bool_value
        self.joint_state_topic   = self.get_parameter('joint_state_topic').get_parameter_value().string_value
        self.joint_target_pos_topic   = self.get_parameter('joint_target_pos_topic').get_parameter_value().string_value
        self.cmd_height_topic    = self.get_parameter('cmd_height_topic').get_parameter_value().string_value
        self.simulation     = self.get_parameter('simulation').get_parameter_value().bool_value
        #self.use_sim_time     = self.get_parameter('use_sim_time').get_parameter_value().bool_value
        self.h_jump     = self.get_parameter('h_jump').get_parameter_value().double_value
        self.CI_dichiarate     = self.get_parameter('CI_dichiarate').get_parameter_value().bool_value
        self.h_landing     = self.get_parameter('h_landing').get_parameter_value().double_value
        self.dx_landing     = self.get_parameter('dx_landing').get_parameter_value().double_value
        self.link_length     = self.get_parameter('link_length').get_parameter_value().double_value
        self.dx_homing    = self.get_parameter('dx_homing').get_parameter_value().double_value
        self.mu     = self.get_parameter('mu').get_parameter_value().double_value
        self.T_homing    = self.get_parameter('T_homing').get_parameter_value().double_value
        self.h_homing     = self.get_parameter('h_homing').get_parameter_value().double_value
        self.T_init    = self.get_parameter('T_init').get_parameter_value().double_value
        self.h_init     = self.get_parameter('h_init').get_parameter_value().double_value
        self.sim_fake_control     = self.get_parameter('sim_fake_control').get_parameter_value().bool_value
                
        
        #breve riprova:
        rclpy.logging.get_logger('rclpy.node').info(f"l= {self.link_length} e h_jump={self.h_jump} meters")
        
        
        self.joint_kp = np.array([   #  variare in base all'atterragio o alla partenza ... VEDI POI (c'e funzione dentro a kin functions)... e serve solo su robot reale
            1.0,
            1.])
        self.joint_kd = np.array([
            1.0,
            1.0])
        
        #inizialize subscribers and publishers
        

        if self.simulation:
            self.joint_target_xi_pub = self.create_publisher(JointState, self.cmd_height_topic, 1) #questo per vedere l'altezza comandata
            self.height_sub  = self.create_subscription(Float64, '/ball_pseudo_link_height', self.height_measure_callback, 1)
            self.joint_sub  = self.create_subscription(JointState, self.joint_state_topic, self.joint_state_callback, 1)
            if self.sim_fake_control:
                self.joint_target_pos_pub = self.create_publisher(Float64MultiArray, self.joint_target_pos_topic, 1)  #cambia tipo messaggio anche qui
            else:
                self.joint_target_pos_pub = self.create_publisher(JointState, self.joint_target_pos_topic, 1) 
        else:  #uso classe JointsCommand piuttosto che JointState...ma forse posso fare due nodi diversi
            self.joint_target_xi_pub = self.create_publisher(JointState, self.cmd_height_topic, 1) #questo per vedere l'altezza comandata
            self.joint_target_pos_pub = self.create_publisher(JointsCommand, self.joint_target_pos_topic, 1)
            self.joint_sub  = self.create_subscription(JointsStates, self.joint_state_topic, self.joint_state_callback, 1)
        
        

        # Initialize buffers as dicts, so it's independent of the order of the joints 
        self.njoint = 3  
        self.joint_names = (  #this order is necessary for the controller work
            'softleg_1_cart_joint',  
            'softleg_1_hip_joint',  
            'softleg_1_knee_joint'
        )
        '''  # e' bene siano sempre 3 adesso, ricordiamo di passare solo gli ultimi due
        if self.Fixed_Cart:
            self.njoint = 2  
            self.joint_names = (  
            'softleg_1_hip_joint',  
            'softleg_1_knee_joint'
            )
        '''
        
        #stato sistema
        self.joint_pos = {self.joint_names[i]:0.0 for i in range(self.njoint)}
        self.joint_pos[self.joint_names[0]] = self.cycle[0,0]  #we have to initialize well it because we consider its numerical derivative
        self.joint_vel = {self.joint_names[i]:0.0 for i in range(self.njoint)}
   
        # timer initializing
        if self.simulation and self.sim_fake_control:
            self.timer = self.create_timer(self.Ts, self.reference_callback_FakeControl)  #CAMBIA QUESTO PER FAKE CONTROL E FAI ALTRA CALLBACK!!
        else:
            self.timer = self.create_timer(self.Ts, self.reference_callback)  #CAMBIA QUESTO PER FAKE CONTROL E FAI ALTRA CALLBACK!!
        rclpy.logging.get_logger('rclpy.node').info('Model loaded. Node ready.')
        self.startup_time = rclpy.clock.Clock().now()
        self.startup_time_obs = self.startup_time


    
    def joint_state_callback(self, msg):
        # Assign to dict using the names in msg.name
        t = rclpy.clock.Clock().now()
        timestamp = t.nanoseconds / 1e9 # [s]
        
        #here I only have to load the hip and knee joint, but it's ok
        for i in range(self.njoint-1):
            if (not np.isnan(msg.position[i]) and (not np.isnan(msg.velocity[i]))):
                self.joint_pos[msg.name[i]] = msg.position[i]
                self.joint_vel[msg.name[i]] = msg.velocity[i]
                #rclpy.logging.get_logger('rclpy.node').info(f"\ncurrent state:{msg.name[i]}") 
        #self.prev_timestamp = timestamp
        
    def height_measure_callback(self, msg):
        # Assign to dict using the names in msg.name
        t = rclpy.clock.Clock().now()
        timestamp = t.nanoseconds / 1e9 # [s]
        
        #TO DO - in the urdf there is the plugin
        
        if not np.isnan(msg.data):
            previous_pos = self.joint_pos[self.joint_names[0]]
            self.joint_pos[self.joint_names[0]] = msg.data - 0.247  #offset between the q-alysis ref and the hip

            self.joint_vel[self.joint_names[0]] = previous_pos - self.joint_pos[self.joint_names[0]] / (timestamp - self.prev_timestamp)

        self.prev_timestamp = timestamp


################################### now I use carrot following to generate references ##########################
    def CarrotFollowing(self):
        #Maybe... I want to consider only the first joint state variables... TO DO changes
        arr = self.cycle      # shape (N,2)
        CI=np.zeros(2*self.njoint)  #current state in PRR
        for i in range(self.njoint):  #names order has to be: CART, HIP, KNEE
            CI[2*i] = self.joint_pos[self.joint_names[i]]
            CI[2*i+1] = self.joint_vel[self.joint_names[i]]
        samples=arr.shape[0]
        
        #vediamo ora punto piu vicino
        dists = np.linalg.norm(arr - CI, axis=1)
        idx = np.argmin(dists)  # indice a minima distanza
        dist_opt=dists[idx]
        
        #calcoliamo  l'x_des, che non est sempiternamente quello a min dist:
        dist_i=0.
        if idx==samples-1:   #faccio col prec in tal caso
            dist_i=np.linalg.norm(arr[idx] - arr[idx-1] )  #distanza tra due valori contigui piu vicini a me
        else:
            dist_i=np.linalg.norm(arr[idx] - arr[idx+1] )  #distanza tra due valori contigui piu vicini a me
            
        delta_s=1+round(dist_opt/dist_i)  #se sono troppo distante non vado sul des ma un poco piu la

        #controllo di non andare oltre dim del mio vettore
        idx_des=idx+delta_s
        if idx+delta_s>samples-1:
            idx_des=samples-1  #saturo qui, sarei nel flight altrimenti
            
        x_des=arr[idx_des] 
        
        q_des=x_des[1:3]
        q_dot_des=x_des[4:6]
        
        return q_des, q_dot_des

####################################### then the callback #########################################################

    def reference_callback(self):
        """
        Callback function for generating the reference.
        """
        
        
        
        
        #calcolo stato in PRR
        current_state=np.zeros(self.njoint*2)
        for i in range(self.njoint):  #names order has to be: CART, HIP, KNEE
            current_state[2*i] = self.joint_pos[self.joint_names[i]]
            current_state[2*i+1] = self.joint_vel[self.joint_names[i]]
        #l'angolo dell'hip ha offset di pi/rispetto a DH
        #current_state[2]=current_state[2] + np.pi/2  #I don't need the offset anymore, since I already put it in the references
    
    
        #per stampare alteza

        height_ref=  JointState()
        height_ref.header.stamp = rclpy.clock.Clock().now().to_msg()  # est clock
        height_ref.name = ['h_des']
        
        #initializing the message
        joint_msg = JointsCommand()
        if self.simulation:
            joint_msg = JointState()
        joint_msg.header.stamp = rclpy.clock.Clock().now().to_msg()  # est clock
        
        
        joint_msg.name = self.joint_names[1:]  #uso stesso ordine, ma solo ultimi due... prismatico non si controlla
        #if self.Fixed_Cart:
            #joint_msg.name = self.joint_names  #uso stesso ordine, ma solo ultimi due... prismatico non si controlla
        

        if rclpy.clock.Clock().now() < (self.startup_time + rclpy.duration.Duration(seconds=self.T_homing/2)):
            #qui traiettoria lineare per arrivare in homing da [0,0]
            rclpy.logging.get_logger('rclpy.node').info('LInear trajectory to q_init...') 
            
            dur = rclpy.clock.Clock().now() - self.startup_time
            t = dur.nanoseconds * 1e-9            # seconds as float
            scale = t / (self.T_homing / 4)
            
            joint_msg.position = [self.q_init[0]  + np.pi/4 , self.q_init[1] - np.pi/4] #now I am debugging !
            joint_msg.velocity = [self.q_dot_init[0], self.q_dot_init[1]]  # Zero velocity during initialization
             
        elif rclpy.clock.Clock().now() < (self.startup_time + rclpy.duration.Duration(seconds=self.T_homing)):  # qui imponiamo le C.I. da analizzare?
            rclpy.logging.get_logger('rclpy.node').info('Moving to initial conditions...') 
                
            joint_msg.position = [self.q_init[0] , self.q_init[1]]   # in questo caso mi metto in posizione di partenza...e c'e' pi/2 di offset
            joint_msg.velocity = [self.q_dot_init[0], self.q_dot_init[1]]  # Zero velocity during initialization
                
        else:    #quindi questo per generare l'effettivo riferimento
            
            rclpy.logging.get_logger('rclpy.node').info('Carrot-chain following...')  

            q_des_vec, q_dot_des_vec = self.CarrotFollowing()  #aggiorna i riferimenti

            # Set both position and velocity references
            joint_msg.position = q_des_vec.tolist()  
            joint_msg.velocity = q_dot_des_vec.tolist()
            
            self.get_logger().info(f'reference joints: {q_des_vec.tolist()} m')
            
        if not self.simulation:  #mando anche i guadagni del PD, ma solo se sono sul robot reale
            joint_msg.kp_scale = self.joint_kp.tolist()
            joint_msg.kd_scale = self.joint_kd.tolist()
            
        # Initialize effort array properly for both Fixed_Cart cases
        if self.Fixed_Cart:
            joint_msg.effort = np.zeros(self.njoint).tolist()  # For Fixed_Cart, all joints are controlled
        else:
            joint_msg.effort = np.zeros(self.njoint-1).tolist()  # For floating cart, only hip/knee controlled
        
        self.joint_target_pos_pub.publish(joint_msg)
        

def main(args=None):
    
    import os

    base_path = os.path.dirname(__file__)           # cartella dove si trova lo script
    
    file_path = os.path.join(base_path, 'utils', 'CicloLimite1.mat')
    
    loaded_data = loadmat(file_path)
    Ts=loaded_data['Ts']
    loaded_cycle = loaded_data['cycle']  # this is the cycle in the entire state space

    #qui il resto normalerrimo
    rclpy.init(args=args)
    controller = LimitCycleController(loaded_cycle, Ts)  #now we don't need the njumps bacause we do carrot-chain 
    rclpy.spin(controller)
    controller.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
