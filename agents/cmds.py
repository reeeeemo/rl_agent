import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from ament_index_python.packages import get_package_share_directory
from interfaces.msg import DroneState

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import VehicleRatesSetpoint
from px4_msgs.msg import VehicleStatus
from sensor_msgs_py import point_cloud2
from sensor_msgs.msg import PointCloud2

from pathlib import Path
import yaml
from stable_baselines3.ppo import PPO
import numpy as np
import pickle

from abc import abstractmethod

from agents.utils.normalize import SelectiveVecNormalize

class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "utils.normalize":
            module = "agents.utils.normalize"
        return super().find_class(module, name)

XY = slice(0, 2)
ELEV = slice(2, 4)
ROT = slice(4, 13)
LIN_VEL = slice(13, 16)
ANG_VEL = slice(16, 19)
PREV_A = slice(19, 23)
OBSTACLES = slice(23, 71)

SECTOR_COUNT = 48
MAX_RANGE = 12.0
DRONE_RADIUS = 0.4

WEIGHT_STR = "updated_thrust_wawa.zip"


class ControllerNode(Node):
    def __init__(self, weights: str = "", normalizer: str = ""):
        super().__init__("controller_node")
        self.get_logger().info("ControllerNode started")

        ### setup quality of service systems to control communications ###
        # https://deepwiki.com/ros2/rclpy/8-quality-of-service
        self.qos_profile_pub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,  # speed
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,  # last n pubs
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.qos_profile_sub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )

        ### setup publishers / subscribers ###
        self.status_sub = self.create_subscription(
            VehicleStatus,
            'fmu/out/vehicle_status_v4',
            self.vehicle_status_callback,
            self.qos_profile_sub
        )
        self.state_sub = self.create_subscription(
            DroneState,
            'drone/state',
            self.drone_state_callback,
            self.qos_profile_sub
        )

        # TODO: add a sub for groundfinder
        self.pub_offboard_mode = self.create_publisher(OffboardControlMode, 'fmu/in/offboard_control_mode', self.qos_profile_pub)
        self.pub_trajectory = self.create_publisher(VehicleRatesSetpoint, 'fmu/in/vehicle_rates_setpoint', self.qos_profile_pub)

        ### state envs ###
        self.dt = 0.02  # 50 Hz
        self.timer = self.create_timer(self.dt, self.step_callback)
        self.nav_state = VehicleStatus.NAVIGATION_STATE_MAX
        self.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        self.arm_length = 0.25
        self.lander_length = 0.227
        self._prev_action = np.zeros(4)

        ### load rl policy + vecnormalize weights ###
        share = Path(get_package_share_directory('rl_agent'))
        weights = share / 'models' / weights
        normalizer = share / 'models' / normalizer

        # loading config file #
        kwargs_yaml = {}
        try:
            yaml_path = str(share / 'config' / 'model.yaml')
            with open(yaml_path, 'r') as f:
                kwargs_yaml = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Config file {yaml_path} not found")
        except Exception as e:
            raise Exception(f"Error: {e} at {yaml_path}")

        # loading model / normalizer #
        try:
            args = kwargs_yaml.get("model_config", {})
            self.model = PPO.load(weights, **args)

            with open(normalizer, "rb") as f:
                self.normalizer = _Unpickler(f).load()
            self.normalizer.training = False
            self.normalizer.norm_reward = False
        except Exception as e:
            raise Exception(f"Error: {e}.")

        self.data = np.zeros(self.model.policy.observation_space.shape, dtype=np.float32)

    @abstractmethod
    def drone_state_callback(self, msg):
        """Callback to give drone state."""
        raise NotImplementedError("drone_state_callback not implemented")        

    def vehicle_status_callback(self, msg):
        """Callback to give vehicle status."""
        print("NAV STATUS: ", msg.nav_state)
        print(" - offboard status: ", VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        self.nav_state = msg.nav_state
        self.arming_state = msg.arming_state

    def _send_heartbeat(self, timestamp: int):
        """Callback to give heartbeat to continue offboard movement"""
        offboard_msg = OffboardControlMode()
        offboard_msg.timestamp = timestamp
        offboard_msg.body_rate = True
        self.pub_offboard_mode.publish(offboard_msg)

    def step_callback(self):
        """Timestep for RL agent to take actions given data."""
        # minimum 2hz heartbeat needed for offboard control
        # https://docs.px4.io/main/en/flight_modes/offboard
        timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self._send_heartbeat(timestamp)

        if (
            self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD and 
            self.arming_state == VehicleStatus.ARMING_STATE_ARMED
           ):
            norm_obs = self.normalizer.normalize_obs(self.data)
            action, _ = self.model.predict(norm_obs, deterministic=True)
            traj_msg = VehicleRatesSetpoint()
            traj_msg.timestamp = timestamp
            traj_msg.roll = float(action[1])
            traj_msg.pitch = float(action[2])
            traj_msg.yaw = float(action[3])
            
            _u = float((action[0] + 1) / 2)
            u_px4 = np.clip(_u, 0.0, 1.0)
            traj_msg.thrust_body = [0.0, 0.0, -u_px4]

            self.pub_trajectory.publish(traj_msg)
            self._prev_action = action

def main(args=None):
    rclpy.init(args=args)
    node = ControllerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()