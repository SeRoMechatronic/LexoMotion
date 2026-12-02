# Catalogue of the robot's regular manoeuvres (what the executor can do)

The executor translates the tactical directive into exactly one of these manoeuvres and runs it for one second under the safety filter:
- Drive straight forward fast (0.26 m/s): clear way ahead for more than 1.5 m.
- Drive straight forward slowly (0.12 m/s): moderate clearance ahead, near people, final approach.
- Arc forward while turning left (0.12 m/s, +0.5 rad/s) or right (-0.5 rad/s): small heading corrections while advancing.
- Strafe sideways to the left or to the right (0.20 m/s): dodge an obstacle or centre in a corridor without changing heading.
- Stop and wait in place: let a person pass, or when every option is unsafe.
- Back up while turning (-0.12 m/s, +0.3 rad/s): get unstuck when blocked in front; the rear is blind.
- Rotate in place to face the goal: large heading errors, before driving.
- Follow the planned route on the robot's own map: the default when the planner has a route, especially to go around obstacles and out of dead ends.
