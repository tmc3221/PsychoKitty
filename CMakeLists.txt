cmake_minimum_required(VERSION 3.16)
project(bordviz_gl)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenGL REQUIRED)
find_package(glfw3 3.3 REQUIRED)

add_executable(bordviz_gl
    src/bordviz.cpp
    external/glad/src/glad.c
)

target_include_directories(bordviz_gl PRIVATE
    external/glad/include
)

target_link_libraries(bordviz_gl
    glfw
    OpenGL::GL
)

