import rclpy
import numpy as np
import yaml
from rclpy.node import Node
from pi3hat_moteus_int_msgs.msg import JointsCommand, JointsStates, PacketPass
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Twist, Point
import time
from std_msgs.msg import Float64MultiArray, MultiArrayDimension

from .utils.cycle_reference import Cycle_Reference   # AAGIUNTO questo e' mio controllore
from .utils.kinematic_functions import Reference_Flight   # AAGIUNTO questo e' mio controllore
from .utils import kinematic_functions as KF

#altri due import per leggere i csv
import csv
import os  #questo per trovare percorso dei file, perche' lo perdo

#cycle reference fa predizione online, qui invece uso la traiettoria in cui la predizione e' fatta a monte... e' come se predicessi dalle CI cosa devo fare in tuto l'arco di tempo

"""
This node subscribes to the joint states topics, and publishes the target joint positions.

joint_pos  ---> | LimitCycle controller | ---> joint_target_pos --> PD contr 

"""

class LimitCycleController(Node):
    def __init__(self, q_des, q_dot_des):
        super().__init__('limitcycle_controller')
        self.time_init = time.time()
        self.q_des = q_des
        self.q_dot_des = q_dot_des
        self.q_init=self.q_des[0]
        self.q_dot_init=self.q_dot_des[0]
        
        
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
        self.rate     = self.get_parameter('rate').get_parameter_value().double_value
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
        
        
        #define derived parameters:
        self.Ts=1/self.rate  #neede to genetrate the reference (predicting using a desiderd model)
        self.joint_kp = np.array([   #  variare in base all'atterragio o alla partenza ... VEDI POI (c'e funzione dentro a kin functions)... e serve solo su robot reale
            1.0,
            1.])
        self.joint_kd = np.array([
            1.0,
            1.0])
        
        #inizialize subscribers and publishers

        if self.simulation:
            self.joint_target_xi_pub = self.create_publisher(JointState, self.cmd_height_topic, 1) #questo per vedere l'altezza comandata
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
        if self.Fixed_Cart:
            self.njoint = 2  
            self.joint_names = (  
            'softleg_1_hip_joint',  
            'softleg_1_knee_joint'
            )
        self.joint_pos = {self.joint_names[i]:0.0 for i in range(self.njoint)}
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
        for i in range(self.njoint):
            if (not np.isnan(msg.position[i]) and (not np.isnan(msg.velocity[i]))):
                self.joint_pos[msg.name[i]] = msg.position[i]
                self.joint_vel[msg.name[i]] = msg.velocity[i]
                #rclpy.logging.get_logger('rclpy.node').info(f"\ncurrent state:{msg.name[i]}") 
        
        
        self.prev_timestamp = timestamp
    

    def reference_callback(self):
        """
        Callback function for generating the reference.
        """
        
        rclpy.logging.get_logger('rclpy.node').info('ci sono') 
        
        
        
        #calcolo stato in PRR
        current_state=np.zeros(self.njoint*2)
        for i in range(self.njoint):  #names order has to be: CART, HIP, KNEE
            current_state[2*i] = self.joint_pos[self.joint_names[i]]
            current_state[2*i+1] = self.joint_vel[self.joint_names[i]]
        #l'angolo dell'hip ha offset di pi/rispetto a DH
        current_state[2]=current_state[2] + np.pi/2  #il resto dovrebbe essere uguale
    
    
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
        #rclpy.logging.get_logger('rclpy.node').info(f"NOMI USATI: {joint_msg.name}")
        if self.Fixed_Cart: #in this case both joints are actuated
            joint_msg.name = self.joint_names  #uso stesso ordine, ma solo ultimi due... prismatico non si controlla
        
        

        if rclpy.clock.Clock().now() < (self.startup_time + rclpy.duration.Duration(seconds=self.T_homing/2)):
            #qui traiettoria lineare per arrivare in homing da [0,0]
            rclpy.logging.get_logger('rclpy.node').info('LInear trajectory to q_init...') 
            
            dur = rclpy.clock.Clock().now() - self.startup_time
            t = dur.nanoseconds * 1e-9            # seconds as float
            scale = t / (self.T_homing / 4)
            
            scale=1 #DEBUGGING

            joint_msg.position  = [  (self.q_init[0] - np.pi/2) * scale,    self.q_init[1]* scale  ]
            joint_msg.position = [self.q_init[0]  - np.pi/4 , self.q_init[1] - np.pi/4] #now I am debugging !
            joint_msg.velocity  = [0.0, 0.0]  # Zero velocity during homing

        elif rclpy.clock.Clock().now() < (self.startup_time + rclpy.duration.Duration(seconds=self.T_homing)):  # qui imponiamo le C.I. da analizzare?
            rclpy.logging.get_logger('rclpy.node').info('Moving to initial conditions...') 
                
            joint_msg.position = [self.q_init[0] - np.pi/2, self.q_init[1]]   # in questo caso mi metto in posizione di partenza...e c'e' pi/2 di offset
            joint_msg.velocity = [0.0, 0.0]  # Zero velocity during initialization
             
                
        else:    #quindi questo per generare l'effettivo riferimento
            
            rclpy.logging.get_logger('rclpy.node').info('Node working... BAU') 

            #prendo primo riferimento e poi lo tolgo dalla lista
            q_des_i = self.q_des.pop(0)  
            q_dot_des_i = self.q_dot_des.pop(0)  # Now also get velocity reference
            
            # Set both position and velocity references
            joint_msg.position = [q_des_i[0] - np.pi/2, q_des_i[1]]  
            joint_msg.velocity = [q_dot_des_i[0], q_dot_des_i[1]]   # Publish velocity references!
            
            # Compute and publish end-effector height reference for visualization
            q_des_RR, q_dot_des_RR = KF.PRR2RR(q_des_i, q_dot_des_i, self.link_length) 
            xi_des, xi_dot_des = KF.KinDir_RR(q_des_RR, q_dot_des_RR, self.link_length)
            
            #height_ref.position = [float(xi_des)] 
            #height_ref.velocity = [float(xi_dot_des)]
        
            #self.joint_target_xi_pub.publish(height_ref)  # Publish height reference for plotting
            
        if not self.simulation:  #mando anche i guadagni del PD, ma solo se sono sul robot reale
            joint_msg.kp_scale = self.joint_kp.tolist()
            joint_msg.kd_scale = self.joint_kd.tolist()
            
        # Initialize effort array properly for both Fixed_Cart cases
        if self.Fixed_Cart:
            joint_msg.effort = np.zeros(self.njoint).tolist()  # For Fixed_Cart, all joints are controlled
        else:
            joint_msg.effort = np.zeros(self.njoint-1).tolist()  # For floating cart, only hip/knee controlled
        
        self.joint_target_pos_pub.publish(joint_msg)
        
        
        
        
        
    ############## CALLBACK CHE SEGUE SOLO PER FINTO CONTROLLO DOVE SI SEGUE ESATTAMENTE IL RIFERIMENTO SU GAZEBO
    def reference_callback_FakeControl(self):
        """
        Callback function for generating the reference.
        """
        
        
        
        #calcolo stato in PRR
        current_state=np.zeros(self.njoint*2)
        for i in range(self.njoint):  #names order has to be: CART, HIP, KNEE
            current_state[2*i] = self.joint_pos[self.joint_names[i]]
            current_state[2*i+1] = self.joint_vel[self.joint_names[i]]
        #l'angolo dell'hip ha offset di pi/rispetto a DH
        current_state[2]=current_state[2] + np.pi/2  #il resto dovrebbe essere uguale
    
        #initializing the message
        joint_msg = Float64MultiArray()
        dim = MultiArrayDimension()
        dim.label = 'joints'
        #dim.label=['softleg_1_hip_joint', 'softleg_1_knee_joint']
        dim.size = 2       # ad esempio 2 giunti... tutto questo lo ha fatto chatgpt, sperem
        dim.stride = 2
        joint_msg.layout.dim = [dim]
        joint_msg.layout.data_offset = 0
        
        #questo per riferimento:
        height_ref=  JointState()
        height_ref.header.stamp = rclpy.clock.Clock().now().to_msg()  # est clock
        height_ref.name = ['h_des']
        
        if rclpy.clock.Clock().now() < (self.startup_time + rclpy.duration.Duration(seconds=self.T_homing/2)):
            #qui traiettoria lineare per arrivare in homing da [0,0]
            rclpy.logging.get_logger('rclpy.node').info('LInear trajectory to q_init...')  
            
            dur = rclpy.clock.Clock().now() - self.startup_time
            t = dur.nanoseconds * 1e-9           # seconds as float
            scale = t / (self.T_homing / 2)
            scale =1

            joint_msg.data = [  (self.q_init[0] - np.pi/2) * scale ,    self.q_init[1]* scale  ]

        elif rclpy.clock.Clock().now() < (self.startup_time + rclpy.duration.Duration(seconds=self.T_homing)):  # qui imponiamo le C.I. da analizzare?
            rclpy.logging.get_logger('rclpy.node').info('Moving to initial conditions...') 
                
            joint_msg.data = [self.q_init[0] - np.pi/2, self.q_init[1]]   # in questo caso mi metto in posizione di partenza...e c'e' pi/2 di offset
            
                
        else:    #quindi questo per generare l'effettivo riferimento
            
            rclpy.logging.get_logger('rclpy.node').info('Node working...') 

            #prendo primo riferimento e poi lo tolgo dalla lista
            q_des_i = self.q_des.pop(0)  
            q_dot_des_i = self.q_dot_des.pop(0)
            
            joint_msg.data = [q_des_i[0] - np.pi/2, q_des_i[1]]  

            
            #qui stampo xi desiderati
            q_des_RR, q_dot_des_RR=KF.PRR2RR(q_des_i, q_dot_des_i,self.link_length)  
            xi_des, xi_dot_des=KF.KinDir_RR(q_des_RR, q_dot_des_RR,self.link_length)
            
            height_ref.position = [float(xi_des)] 
            height_ref.velocity = [float(xi_dot_des)]
            
            self.joint_target_xi_pub.publish(height_ref)
            
        self.joint_target_pos_pub.publish(joint_msg)
    

def main(args=None):
    
    import os

    base_path = os.path.dirname(__file__)           # cartella dove si trova lo script
    #file_path = os.path.join(base_path, 'utils', 'q_PRR_interp_hi025mu1f500hj005hl03dxi008dxl003_filtered.csv')
    #file_path_dot = os.path.join(base_path, 'utils', 'q_dot_PRR_interp_hi025mu1f500hj005hl03dxi008dxl003_filtered.csv')
    #il seguete di lore comanda solo in posizione:
    #file_path = os.path.join(base_path, 'utils', 'LoreReferences.csv')
    file_path = os.path.join(base_path, 'utils', 'q_PRR_interp_hi01mu05f350hj02hl03dxi005dxl005_filtered.csv')
    file_path_dot = os.path.join(base_path, 'utils', 'q_dot_PRR_interp_hi01mu05f350hj02hl03dxi005dxl005_filtered.csv')

    
        #qui carico i csv:
        # --- Lettura di q_PRR.csv ---
    q_PRR_list = []
    with open(file_path , newline='') as f_prr:  #parametri dell'esperimento sono i valori nel nome del csv
        reader_prr = csv.reader(f_prr)
        headers = next(reader_prr)  # salta l’intestazione
        for row in reader_prr:
            # row è [q1, q2]
            q1, q2 = row
            q_PRR_list.append([float(q1), float(q2)])

    # --- Lettura di q_dot_PRR.csv ---
    q_dot_PRR_list = []
    with open(file_path_dot , newline='') as f_dprr:
        reader_dprr = csv.reader(f_dprr)
        headers = next(reader_dprr)  # salta l’intestazione
        for row in reader_dprr:
            # row è [qdot1, qdot2]
            dq1, dq2 = row
            q_dot_PRR_list.append([float(dq1), float(dq2)])
    
    #qui il resto normalerrimo
    rclpy.init(args=args)
    controller = LimitCycleController(q_PRR_list,q_dot_PRR_list)  #cambia questa inizializzazione e via
    rclpy.spin(controller)
    controller.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
