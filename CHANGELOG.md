# Changelog

## 0.1.0 (2026-12-14)

First release for the qualifier briefing. Ranges, scoring weights, objects and the submission format are drafts
until the 1.0 release (its date is announced later).

- Environments `geniac/Table-v0` (mug and coaster at random positions and rotations on the table) and
  `geniac/Circle-v0` (an example: the mug rides a circular belt, radius 0.30 m, at 6 cm/s;
  coaster at the centre).
  OpenArm v2 Cell from `openarm-mujoco==3.1.0` (Enactic, Apache-2.0), MuJoCo 4.1.0.
- Observation: 16-value state (both arms' joint positions, both grippers) and 5 camera images from 4 cameras
  (the head camera is a ZED Mini stereo pair) at native resolution, and the depth image of the ceiling camera
  (uint16 millimetres, aligned to the ceiling image, as a RealSense D435). Action: 16 values (joint position targets,
  gripper commands 0-1). 30 Hz, synchronous, 30 s episodes.
- Start pose of both scenes: the arms pulled back toward the robot, out of the table placement range
  (x 0.40-0.59 m, y -0.42-0.42 m, reachable by either arm); the lifter at its lowest position.
- Appearance randomisation (light direction and brightness, mug and table colour), on by default.
- Scorer: base points reach 0.15, grasp 0.25, lift 0.10, place 0.40, upright 0.10 and bonuses handle direction
  0.25, time to place 0.25 (maximum 1.5, x100 for points); grasp needs both fingers on the mug for 0.5 s;
  placement is judged by the outcome (no lift needed), full within 2 cm of the coaster centre and falling linearly
  to 0 at 10 cm, and upright, handle and time are scaled by the same fraction;
  tie-breakers; weights and thresholds configurable.
- Scripted experts (privileged): table (one arm, six grasp directions) and circle (either arm; picks the arm,
  grasp direction and timing from the mug's position, speed and rotation). Success on the 100 practice seeds:
  table 34, circle 14.
- Tools: `geniac-render`, `geniac-view`, `geniac-demo`, `geniac-record` (LeRobot 0.7.1 datasets, format v3.0,
  at 30 fps, the ceiling depth as a LeRobot depth video, failed demos dropped), `geniac-eval` (a Python policy class on the public practice seeds; an episode
  scores 0 when the policy raises, returns an invalid action or exceeds the provisional inference time limit of 60 s).
- Examples: random policy, replay of a recorded demo, policy template.
- Public practice seeds: table 1000000-1000099, circle 2000000-2000099.
