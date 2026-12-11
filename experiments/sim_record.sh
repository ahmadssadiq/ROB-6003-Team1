#!/bin/bash
# Simulated mission with a bag of the planned path, true pose and EKF pose: sim_record.sh <out dir> "<request>"
source /home/team20/miniforge3/etc/profile.d/conda.sh && conda activate ros_mujoco
source /opt/ros/jazzy/setup.bash && source /home/team20/FOR26/ros_ws/install/setup.bash
export ROS_DOMAIN_ID=72 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST MUJOCO_GL=egl
mkdir -p "$1"
ros2 bag record -s mcap -o "$1/bag" /true_pose /robot_pose /planned_path /mission_status /occupancy_grid /room_map /objects /tracking_error /detected_markers > "$1/bag.log" 2>&1 &
BAG=$!
sleep 3
ros2 launch roomrunner_bringup sim.launch.py request:="$2" > "$1/sim.log" 2>&1 &
SIM=$!
for i in $(seq 1 120); do
  sleep 5
  if grep -qE "\] (DONE|FAILED)|: DONE|: FAILED" "$1/sim.log"; then sleep 3; break; fi
done
kill -INT $BAG; sleep 2
kill -INT $SIM; sleep 5; pkill -INT -P $SIM 2>/dev/null
echo finished
