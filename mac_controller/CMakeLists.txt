cmake_minimum_required(VERSION 3.10)
project(music_controller CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

find_package(PkgConfig REQUIRED)
pkg_check_modules(MPDCLIENT REQUIRED libmpdclient)

# The reusable music controller (later linked into the gesture app)
add_library(player STATIC src/player.cpp)
target_include_directories(player PUBLIC include ${MPDCLIENT_INCLUDE_DIRS})
target_link_directories(player PUBLIC ${MPDCLIENT_LIBRARY_DIRS})
target_link_libraries(player PUBLIC ${MPDCLIENT_LIBRARIES})
target_compile_definitions(player PRIVATE MC_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

# Keyboard test: n/p/t/s/u/d keys -> MPD
add_executable(test_player src/test_player.cpp)
target_link_libraries(test_player player)

# Network version of test_player: gesture names from the Raspberry Pi -> MPD
add_executable(gesture_server src/gesture_server.cpp)
target_link_libraries(gesture_server player)
