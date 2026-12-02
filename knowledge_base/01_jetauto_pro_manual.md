# JetAuto Pro (molonbot) operating manual: specifications and limits

The JetAuto Pro is a compact mobile manipulator with a four-wheel mecanum base. Its collision footprint, wheels included, is 0.30 m long and 0.26 m wide, and the costmaps use a circumscribed robot radius of 0.17 m. Doors of 0.9 m and corridors of 1.5 m are therefore wide enough, but the robot must stay centred: a clearance of less than 0.10 m on either side leaves no room for heading errors.

Velocity limits. The navigation stack limits forward speed to 0.26 m/s and rotation to 1.0 rad/s. Lateral motion (strafing) is possible because of the mecanum rollers, up to 0.20 m/s. The base accelerates at about 2 m/s^2 and 20 rad/s^2, so it can stop from full speed within a few centimetres; the real hazard is reaction latency, not braking distance. The motor board has a dead-man timer: if no new command arrives within 0.3 s the base stops by itself.

Actuation accuracy. Measured on the real robot, the base executes about 98.5 % of the commanded forward motion, 100 % of the lateral motion and 97.8 to 102.2 % of the commanded rotation. Long open-loop manoeuvres therefore drift; prefer closed-loop manoeuvres (rotate towards the goal, follow the planned route) when precision matters, for example in the final approach to the goal, whose tolerance is 0.15 m.

Lidar. The 2D lidar (YDLidar G4) is mounted 0.096 m ahead of the base centre and spins at 11.8 Hz with 756 beams, range 0.12 to 16 m and about 5 mm of noise. The chassis blocks every beam more than 95 degrees away from the front: the robot is blind behind itself. Backing up is only safe over ground that the robot has just seen, and the safety filter uses the robot's own memory for the rear. Thin or low objects below the lidar plane (about 0.13 m high) may not be seen.

Safety filter. Every command passes through a safety filter at 20 Hz that sweeps the real footprint forward over the braking time plus latency. When the filter reduces or cancels a command, the chosen manoeuvre was too aggressive for the current clearance: choose a slower or different manoeuvre instead of insisting.
