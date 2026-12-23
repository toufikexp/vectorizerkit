cmake_minimum_required(VERSION 3.18...3.31)
project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# FREE_THREADED is a no-op on regular builds and marks the module as safe
# for free-threaded CPython (3.13t+); the core keeps no mutable global state.
nanobind_add_module(_core NB_STATIC FREE_THREADED src/core.cpp)
target_include_directories(_core PRIVATE src)

install(TARGETS _core LIBRARY DESTINATION vectorizerkit)
