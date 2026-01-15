cmake_minimum_required(VERSION 3.0.2)
project(lightglue_feature_tracker)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  cv_bridge
  message_filters
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/feature_tracker_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)

install(DIRECTORY config/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/config
)

install(DIRECTORY lightglue/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/lightglue
)
