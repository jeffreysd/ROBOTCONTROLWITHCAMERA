cmake_minimum_required(VERSION 3.21)
project(Robot LANGUAGES CXX)

# ---- Build type ----
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Make package lookup paths available BEFORE find_package().
list(APPEND CMAKE_PREFIX_PATH "/opt/openrobots")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

# EtherCAT: prefer a package / Find module if present, otherwise fall back to manual lookup.
find_package(EtherCAT QUIET)
if(EtherCAT_FOUND)
  message(STATUS "Found EtherCAT via find_package()")
else()
  find_path(EtherCAT_INCLUDE_DIR
    NAMES ecrt.h ethercat.h
    PATHS
      /usr/include
      /usr/local/include
      /usr/include/x86_64-linux-gnu
      /opt/etherlab/include
      /opt/ethercat/include
  )
  find_library(EtherCAT_LIBRARY
    NAMES ethercat ecrt
    PATHS
      /usr/lib
      /usr/local/lib
      /usr/lib/x86_64-linux-gnu
      /opt/etherlab/lib
      /opt/ethercat/lib
  )
  if(NOT EtherCAT_INCLUDE_DIR OR NOT EtherCAT_LIBRARY)
    message(FATAL_ERROR
      "EtherCAT not found. Either provide a working find_package(EtherCAT) module/config, "
      "or make sure EtherCAT_INCLUDE_DIR and EtherCAT_LIBRARY can be discovered."
    )
  endif()
  message(STATUS "Found EtherCAT manually: include='${EtherCAT_INCLUDE_DIR}', lib='${EtherCAT_LIBRARY}'")
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(ModBus REQUIRED IMPORTED_TARGET libmodbus)

find_package(pinocchio REQUIRED)
find_package(ruckig CONFIG REQUIRED)
message(STATUS "Found Ruckig")

set(PROJECT_INCLUDE_DIRS
  ${OpenCV_INCLUDE_DIRS}
  ${CMAKE_CURRENT_LIST_DIR}/include/basic_library
  ${CMAKE_CURRENT_LIST_DIR}/include/basic_library/communication
  ${CMAKE_CURRENT_LIST_DIR}/include
  ${CMAKE_CURRENT_LIST_DIR}/include/robot
  ${CMAKE_CURRENT_LIST_DIR}/include/robot/jaka
  ${CMAKE_CURRENT_LIST_DIR}/include/sensor/camera/luminwave
  ${CMAKE_CURRENT_LIST_DIR}/include/vision/onnxruntime
  ${CMAKE_CURRENT_LIST_DIR}/include/vision/shape_recognition
  ${CMAKE_CURRENT_LIST_DIR}/include/vision/yolo
)

if(EtherCAT_FOUND)
  list(APPEND PROJECT_INCLUDE_DIRS ${EtherCAT_INCLUDE_DIR})
else()
  list(APPEND PROJECT_INCLUDE_DIRS ${EtherCAT_INCLUDE_DIR})
endif()

# Keep current project layout for now.
aux_source_directory(${CMAKE_CURRENT_LIST_DIR}/src/basic_library Basic_Library)
aux_source_directory(${CMAKE_CURRENT_LIST_DIR}/src/basic_library/communication Communication)
aux_source_directory(${CMAKE_CURRENT_LIST_DIR}/src/robot Robot_Sources)
aux_source_directory(${CMAKE_CURRENT_LIST_DIR}/src/sensor/camera/luminwave LuminWave_D3C_RGBD)
aux_source_directory(${CMAKE_CURRENT_LIST_DIR}/src/vision/shape_recognition Shape_Recognition)
aux_source_directory(${CMAKE_CURRENT_LIST_DIR}/src/vision/yolo YOLO)

add_executable(${PROJECT_NAME}
  ${Basic_Library}
  ${Communication}
  ${Robot_Sources}
  ${LuminWave_D3C_RGBD}
  ${Shape_Recognition}
  ${YOLO}
  main.cpp
  src/ui_server_min.cpp
)

add_executable(prep_pose_library_generator
  src/prep_pose_library_generator.cpp
  src/robot/application_defaults.cpp
)

add_executable(camera_capture_once
  ${Basic_Library}
  ${Communication}
  ${Robot_Sources}
  ${LuminWave_D3C_RGBD}
  camera_capture_once.cpp
)

add_executable(rt_csv_fk_export
  ${Basic_Library}
  ${Communication}
  ${Robot_Sources}
  src/rt_csv_fk_export.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE ${PROJECT_INCLUDE_DIRS})
target_include_directories(prep_pose_library_generator PRIVATE ${PROJECT_INCLUDE_DIRS})
target_include_directories(camera_capture_once PRIVATE ${PROJECT_INCLUDE_DIRS})
target_include_directories(rt_csv_fk_export PRIVATE ${PROJECT_INCLUDE_DIRS})

target_compile_definitions(${PROJECT_NAME} PRIVATE
  ONNXRUNTIME_MODEL_DIR="${CMAKE_CURRENT_LIST_DIR}/lib/vision/yolo/best.onnx"
)

target_link_directories(${PROJECT_NAME} PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/lib/vision/onnxruntime
  ${CMAKE_CURRENT_LIST_DIR}/lib/sensor/camera/luminwave
)
target_link_directories(camera_capture_once PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/lib/sensor/camera/luminwave
)

if(EtherCAT_FOUND AND TARGET EtherCAT::EtherCAT)
  set(_ETHERCAT_LINK_TARGET EtherCAT::EtherCAT)
elseif(EtherCAT_FOUND AND DEFINED EtherCAT_LIBRARY)
  set(_ETHERCAT_LINK_TARGET ${EtherCAT_LIBRARY})
else()
  set(_ETHERCAT_LINK_TARGET ${EtherCAT_LIBRARY})
endif()

target_link_libraries(${PROJECT_NAME} PRIVATE
  ${OpenCV_LIBRARIES}
  ${_ETHERCAT_LINK_TARGET}
  ${CMAKE_CURRENT_LIST_DIR}/lib/vision/onnxruntime/libonnxruntime.so
  ${CMAKE_CURRENT_LIST_DIR}/lib/sensor/camera/luminwave/libd3_c_sdk.so.3.3.1.0
  PkgConfig::ModBus
  pinocchio::pinocchio
  Eigen3::Eigen
  ruckig::ruckig
)

target_link_libraries(prep_pose_library_generator PRIVATE
  pinocchio::pinocchio
  Eigen3::Eigen
)

target_link_libraries(camera_capture_once PRIVATE
  ${OpenCV_LIBRARIES}
  ${_ETHERCAT_LINK_TARGET}
  ${CMAKE_CURRENT_LIST_DIR}/lib/sensor/camera/luminwave/libd3_c_sdk.so.3.3.1.0
  PkgConfig::ModBus
  pinocchio::pinocchio
  Eigen3::Eigen
  ruckig::ruckig
)

target_link_libraries(rt_csv_fk_export PRIVATE
  ${_ETHERCAT_LINK_TARGET}
  PkgConfig::ModBus
  pinocchio::pinocchio
  Eigen3::Eigen
  ruckig::ruckig
)
