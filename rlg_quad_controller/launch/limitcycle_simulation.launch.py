import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

######### the model are in /home/michele/policy_to_test
def generate_launch_description():
    ld = LaunchDescription()

    #lascio solo i parametri della simulazione, tolti quelli delle NN
    params = os.path.join(
        get_package_share_directory('rlg_quad_controller'),
        'config',
        'softleg_simulation_config.yaml'
        )
    
    #QUESTO DA MODIFICARE NEL MIO DEI CICLI
    node=Node(
        package = 'rlg_quad_controller',
        name = 'limitcycle_controller',
        executable = 'limitcycle_controller',
        parameters = [params]
    )
    
    node_height=Node(
        package = 'rlg_quad_controller',
        name = 'tf_ball_pseudo_listener',
        executable = 'tf_ball_pseudo_listener'
    )

    ld.add_action(node)
    ld.add_action(node_height)
    return ld