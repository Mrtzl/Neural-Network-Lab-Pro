cmake_minimum_required(VERSION 3.18)
project(nnlab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(nnlab SHARED
        jni_bridge.cpp
        engine/tensor.cpp
        engine/nn.cpp
        engine/dataset.cpp
        engine/model.cpp)

target_compile_options(nnlab PRIVATE -O2 -fexceptions -frtti -Wall)
target_link_libraries(nnlab log)
