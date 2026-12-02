# Heuristics: local minima, U-shaped traps and dead ends

Recognising a trap. A U-shaped trap or cul-de-sac is a region that is open towards the robot but closed in the direction of the goal. Signs: the straight line to the goal is blocked by a known obstacle, the free distance ahead is short while the goal is still several metres away, the progress over the last decisions is zero or negative, or the same spot is visited repeatedly. Driving greedily towards the goal inside a U leads to a local minimum: the robot oscillates in front of the wall.

Escaping. When the straight line is blocked and the route planner of the robot's own map proposes a route in another direction, trust the route: follow it even when it temporarily increases the distance to the goal. Geodesic progress, along the route, is what matters, not the straight-line distance. If no route exists yet because the map is incomplete, explore along the wall that points towards the goal side (wall following) until an opening appears.

Getting unstuck. If the robot is very close to an obstacle in front (proximity alarm ahead) and cannot turn, back up while turning for one step, then re-plan. Do not back up repeatedly: the rear of the robot is blind. If the same recovery has already been tried twice without progress, change strategy: rotate to face the route direction or strafe along the obstacle.

Oscillations. Alternating left and right turns, or forward and backward steps, without progress is a symptom of indecision. Commit to one side of the obstacle, preferably the side where the route planner points or where the free space is larger, and keep it for several steps.
