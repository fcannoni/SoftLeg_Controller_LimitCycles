#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import tf2_ros
import tf2_geometry_msgs
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Float64
from rclpy.duration import Duration
import math

class TFListenerNode(Node):
    def __init__(self):
        super().__init__('tf_listener_ball_pseudo_link')
        
        # Initialize TF2 buffer and listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        # Publisher for z-coordinate
        self.z_coord_pub = self.create_publisher(Float64, '/ball_pseudo_link_height', 10)
        
        # Parameters for frame names
        self.declare_parameter('target_frame', 'softleg_1_ball_pseudo_link')
        self.declare_parameter('reference_frame', 'world')
        self.declare_parameter('publish_frequency', 300.0)  # 300 Hz to match Gazebo plugins
        
        self.target_frame = self.get_parameter('target_frame').get_parameter_value().string_value
        self.reference_frame = self.get_parameter('reference_frame').get_parameter_value().string_value
        self.publish_frequency = self.get_parameter('publish_frequency').get_parameter_value().double_value
        
        # Timer for publishing at specified frequency
        timer_period = 1.0 / self.publish_frequency  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)
        
        # Variables to store transform data
        self.current_z = 0.0
        self.transform_available = False
        
        self.get_logger().info(f'TF Listener node initialized')
        self.get_logger().info(f'Target frame: {self.target_frame}')
        self.get_logger().info(f'Reference frame: {self.reference_frame}')
        self.get_logger().info(f'Publishing frequency: {self.publish_frequency} Hz')

    def timer_callback(self):
        try:
            # Get the transform from reference_frame to target_frame
            transform = self.tf_buffer.lookup_transform(
                self.reference_frame,
                self.target_frame,
                rclpy.time.Time(),  # Get latest available transform
                timeout=Duration(seconds=0.1)  # 100ms timeout
            )
            
            # Extract z-coordinate
            self.current_z = transform.transform.translation.z
            self.transform_available = True
            
            # Create and publish Float64 message with z-coordinate
            z_msg = Float64()
            z_msg.data = self.current_z
            self.z_coord_pub.publish(z_msg)
            
            # Log periodically (every 100 messages to avoid spam)
            '''
            if self.get_clock().now().nanoseconds % (int(1e9)) < (1e9 / self.publish_frequency):
                self.get_logger().info(f'Ball pseudo link height (z): {self.current_z:.4f} m')
            '''
            
                
        except tf2_ros.LookupException as e:
            if self.transform_available:  # Only log if we previously had transforms
                self.get_logger().warn(f'Transform lookup failed: {str(e)}')
            self.transform_available = False
            
        except tf2_ros.ConnectivityException as e:
            self.get_logger().warn(f'Transform connectivity error: {str(e)}')
            self.transform_available = False
            
        except tf2_ros.ExtrapolationException as e:
            self.get_logger().warn(f'Transform extrapolation error: {str(e)}')
            self.transform_available = False
            
        except Exception as e:
            self.get_logger().error(f'Unexpected error in transform lookup: {str(e)}')
            self.transform_available = False

    def get_current_z_coordinate(self):
        """Public method to get the current z-coordinate"""
        return self.current_z if self.transform_available else None
        
    def get_full_transform(self):
        """Get the full transform if needed for debugging"""
        try:
            transform = self.tf_buffer.lookup_transform(
                self.reference_frame,
                self.target_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.1)
            )
            return transform
        except Exception as e:
            self.get_logger().error(f'Could not get full transform: {str(e)}')
            return None

def main(args=None):
    rclpy.init(args=args)
    
    try:
        tf_listener_node = TFListenerNode()
        rclpy.spin(tf_listener_node)
    except KeyboardInterrupt:
        pass
    finally:
        if 'tf_listener_node' in locals():
            tf_listener_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()