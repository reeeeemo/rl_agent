import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from interfaces.msg import DroneState

from px4_msgs.msg import VehicleOdometry

import numpy as np

class StateNode(Node):
    def __init__(self):
        super().__init__("state_node")
        self.get_logger().info("StateNode started")

        ### qos systems ###
        qos_profile_pub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,  # speed
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,  # last n pubs
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        qos_profile_sub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=0
        )

        ### publishers / subscribers ###
        self.state_pub = self.create_publisher(
            DroneState,
            'drone/state',
            qos_profile_pub
        )
        # position, quaternion, velocity, angular vel
        self.odometry_sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/out/vehicle_odometry',
            self.odometry_callback,
            qos_profile_sub
        )


        ### state envs ###
        self.dt = 0.02  # 50Hz
        self.timer = self.create_timer(self.dt, self.state_callback)
        # TODO: future works will contain publishing real waypoints. for now
        # just a goal xyz
        self.data = {
            "xyz": np.zeros(3, dtype=np.float32),
            "rot": np.eye(3, dtype=np.float32),
            "vel": np.zeros(3, dtype=np.float32),
            "ang_vel": np.zeros(3, dtype=np.float32)
        }
        self.goal_xyz = np.array([0, 0, -5], dtype=np.float32)

    def state_callback(self):
        """Timestep for State to publish Drone state data."""
        #timestamp = int(self.get_clock().now().nanoseconds / 1000)
        state = DroneState()
        state.position = self.data["xyz"].tolist()
        state.rotation = self.data["rot"].ravel()
        state.linear_velocity = self.data["vel"].tolist()
        state.angular_velocity = self.data["ang_vel"].tolist()
        self.state_pub.publish(state)

    def odometry_callback(self, msg: VehicleOdometry):
        """Timestep for getting and setting vehicle odometry"""
        self.data["xyz"] = self.goal_xyz - np.asarray(msg.position, dtype=np.float32)
        self.data["rot"] = self._convert_quat_to_rot_mat(msg.q)
        self.data["vel"] = np.asarray(msg.velocity, dtype=np.float32)
        self.data["ang_vel"] = np.asarray(msg.angular_velocity, dtype=np.float32)

    def _convert_quat_to_rot_mat(self, q: np.ndarray):
        """Converts a quaternion to a rotation matrix."""
        # https://automaticaddison.com/how-to-convert-a-quaternion-to-a-rotation-matrix/
        w, x, y, z = np.asarray(q, dtype=np.float32).reshape(-1)
        return np.array([
            [2*(w*w + x*x) - 1, 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 2*(w*w + y*y) - 1, 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 2*(w*w + z*z) - 1],
        ], dtype=np.float32)

def main(args=None):
    rclpy.init(args=args)
    node = StateNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()