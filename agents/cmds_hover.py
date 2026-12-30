import rclpy
import numpy as np
from agents.cmds import ControllerNode

XYZ = slice(0, 3)
ELEV = slice(3, 5)
ROT = slice(5, 14)
LIN_VEL = slice(14, 17)
ANG_VEL = slice(17, 20)
PREV_A = slice(20, 24)

WEIGHT_STR = "new_hover_wawa.zip"

class ControllerHoverNode(ControllerNode):
    def __init__(self):
        super().__init__(WEIGHT_STR, "vec_normalize.pkl")
        self.target_cell = np.array([0.0, 0.0, -5.0], dtype=np.float32)
        
    def drone_state_callback(self, msg):
        """Callback to give drone state."""
        R = np.asarray(msg.rotation, dtype=np.float32).reshape(3, 3)
        d = self.target_cell - np.asarray(msg.position)
        self.data[XYZ] = (R.T @ d)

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

def main(args=None):
    rclpy.init(args=args)
    node = ControllerHoverNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()