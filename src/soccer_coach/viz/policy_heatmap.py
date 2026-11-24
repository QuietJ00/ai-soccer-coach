"""Policy heatmap: x = time step, y = score diff, cell = optimal action. Owner: antigravity.

Input is a `Policy` (dict[State, Action]) from soccer_coach.mdp.spaces; fix the other
state variables (subs_left, man_adv, fatigue) via arguments. Develop against a fake
policy until the solver lands.
"""
