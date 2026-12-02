# Protocol: people and dynamic obstacles in shared spaces

Moving obstacles appear in the lidar as small round objects (legs or bodies of about 0.5 m) whose distance changes between decisions without the robot moving towards them. Treat any object that approaches as a person.

Keep a comfort distance of 0.5 m from people. When a person is crossing in front of the robot at less than 1.0 m, stop and wait for one step: people walk at 0.3 to 0.8 m/s, faster than the robot, and the gap usually clears within one or two seconds. Waiting is better than racing a person through a gap.

When a person is approaching head-on in an aisle, move to one side by strafing (the side with more free space) and slow down; do not stop in the middle of a narrow aisle. When overtaking or passing a standing person, pass on the side with more free space at the cautious speed.

If proximity alarms fire because a person is very close, do not drive forward; stop or move away laterally. Never back up towards a person you cannot see: the rear of the lidar is blind.

In warehouses, loose boxes on the floor are static: once a box has been seen, route around it with the route planner rather than stopping.
