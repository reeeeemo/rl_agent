import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

from geometry_msgs.msg import PointStamped
from sensor_msgs_py import point_cloud2
from sensor_msgs.msg import PointCloud2

import numpy as np
import pickle

from agents.cmds import ControllerNode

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


class ControllerSurveyNode(ControllerNode):
    def __init__(self):
        super().__init__(WEIGHT_STR, "vec_normalize.pkl")

        ### setup any additional services for surveying
        target_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.target_cell_sub = self.create_subscription(
            PointStamped,
            'mapper/target_cell',
            self.target_cell_callback,
            target_qos
        )
        # lidar pts for obstacles
        self.lidar_sub = self.create_subscription(
            PointCloud2,
            '/lidar/points',
            self.lidar_callback,
            self.qos_profile_sub
        )
        # TODO: add a sub for groundfinder
        self.target_cell = np.zeros(2)

    def drone_state_callback(self, msg):
        """Callback to give drone state."""
        R = np.asarray(msg.rotation, dtype=np.float32).reshape(3, 3)
        d = np.array(
            [*(self.target_cell - np.asarray(msg.position[:2])), 0.0], dtype=np.float32
        )
        self.data[XY] = (R.T @ d)[:2]

        def get_cur_elevation(z):
            # TODO: add ground / ceiling rangefinder height values
            # only takes the drones Z value
            # though it is flat in the original scene, something to note when adding bumpy terrain.
            arm_drop = self.arm_length * np.sqrt(R[2, 0]**2 + R[2, 1]**2)
            lander_drop = self.lander_length * np.maximum(R[2, 2], 0.0)
            lowest_clearance = (-z) - np.maximum(arm_drop, lander_drop)

            return np.array([lowest_clearance, 30.0 - (-z)])

        self.data[ELEV] = get_cur_elevation(msg.position[2])
        self.data[ROT] = msg.rotation
        self.data[LIN_VEL] = R.T @ np.asarray(msg.linear_velocity, dtype=np.float32)
        self.data[ANG_VEL] = msg.angular_velocity
        self.data[PREV_A] = self._prev_action

    def target_cell_callback(self, msg):
        """Callback to get target cell."""
        self.target_cell = np.array([msg.point.x, msg.point.y])

    def lidar_callback(self, msg: PointCloud2):
        """Timestep for setting obstacles based on lidar pointcloud."""
        sectors = np.full(SECTOR_COUNT, MAX_RANGE, dtype=np.float32)

        for pt in point_cloud2.read_points(msg, field_names=("x", "y"), skip_nans=True):
            if getattr(getattr(pt, "dtype", None), "names", None):
                x, y = float(pt["x"]), float(pt["y"])
            else:
                x, y = float(pt[0]), float(pt[1])

            ### check if in distance, else don't touch ###
            dist = np.hypot(x, y)  # dist from lidar origin
            if not (0.1 <= dist <= MAX_RANGE):
                continue

            angle = np.arctan2(y, x)  # direction in lidar frame
            sector_width = 2 * np.pi / SECTOR_COUNT
            idx = int(np.floor((angle + sector_width / 2) / sector_width)) % SECTOR_COUNT
            sectors[idx] = min(sectors[idx], dist)

        ### normalize to 0->1 where 0=nothing and 1=obstacle right in front ###
        self.data[OBSTACLES] = np.clip((MAX_RANGE - sectors) / (MAX_RANGE - DRONE_RADIUS), 0.0, 1.0)
        
def main(args=None):
    rclpy.init(args=args)
    node = ControllerSurveyNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()