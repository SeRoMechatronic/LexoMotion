# Protocol: goal approach, progress and efficiency

Efficiency. The robot is evaluated on reaching the goal without collisions and along a short path (SPL). Unnecessary stops, back-and-forth manoeuvres and detours lower the score. When the way is clear and the route planner points close to straight ahead, drive forward fast or follow the route.

Orientation first. If the goal or the route direction is more than 60 degrees away from the heading, rotate first; driving in an arc with a large heading error wastes path length.

Final approach. Within 1.0 m of the goal, slow down: the goal is reached when the robot centre is within 0.15 m of it, and a fast open-loop manoeuvre can overshoot. Following the route planner or rotating towards the goal and then driving cautiously are the precise options.

Using the route planner. The robot builds a map of what it has seen and plans a route on it, treating unseen space as free. The route is reliable around known obstacles and becomes better as the robot explores. If the route direction and the goal direction disagree, the straight line is blocked: follow the route.

Time budget. Each decision lasts one second. An episode times out after about three times the time the shortest path would need at 0.2 m/s; long hesitations cause timeouts.
