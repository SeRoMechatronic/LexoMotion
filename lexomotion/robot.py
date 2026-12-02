"""Parameters of the Hiwonder JetAuto Pro used in the paper, MEASURED on the
physical robot or on its Isaac Sim twin (see ``configs/robot/jetauto_pro.yaml``
for the source of every number):

* footprint, accelerations and turn factor: the calibrated virtual base of the
  Isaac Sim twin;
* YDLidar G4: 756 rays, 11.8 Hz, 0.12-16 m, 0.0048 m of range noise measured
  with the robot standing still; beyond +-1.65 rad the chassis blocks the beam;
* velocity limits: the robot's Nav2 configuration (0.26 m/s and 1.0 rad/s) and
  the manufacturer's lateral limit of the mecanum base (0.20 m/s).
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RobotParams:
    length: float = 0.30            # m, collision footprint (wheels included)
    width: float = 0.26             # m
    radius: float = 0.17            # m, robot_radius of the Nav2 costmaps
    lidar_x: float = 0.096          # m, base -> lidar extrinsic (forward offset)
    acc_lin: float = 2.0            # m/s^2
    acc_ang: float = 20.0           # rad/s^2
    turn_factor: float = 0.99       # steady-state fraction of the commanded rotation
    v_max: float = 0.26             # m/s (robot's Nav2)
    vy_max: float = 0.20            # m/s lateral (mecanum, manufacturer limit)
    w_max: float = 1.0              # rad/s (robot's Nav2)
    # YDLidar G4
    n_rays: int = 756
    lidar_hz: float = 11.8
    r_min: float = 0.12
    r_max: float = 16.0
    blocked_angle: float = 1.65     # rad: |angle| above this is blocked by the chassis
    range_noise: float = 0.0048     # m (measured standard deviation)

    @property
    def half_diag(self) -> float:
        return 0.5 * math.hypot(self.length, self.width)


ROBOT = RobotParams()
