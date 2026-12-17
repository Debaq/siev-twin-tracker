# Comparacion con PuRe/PuReST. Requiere el codigo de referencia fuera del repo:
#   git clone https://github.com/tcsantini/eyerec.git <dir>   y OpenCV 4 (con OpenCV 5 no compila)
#   cmake -S . -B build -DEYEREC_DIR=<dir>/cpp -DCMAKE_PREFIX_PATH=<entorno con OpenCV 4> && cmake --build build
cmake_minimum_required(VERSION 3.10)
project(comparacion_pure LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
add_subdirectory(${EYEREC_DIR} eyerec)
find_package(OpenCV REQUIRED)
add_executable(correr_pure correr_pure.cpp)
target_link_libraries(correr_pure eyerec::eyerec ${OpenCV_LIBS})
# En vivo con la mascara (necesita OpenCV con highgui y videoio V4L2)
add_executable(vivo_pure vivo_pure.cpp)
target_link_libraries(vivo_pure eyerec::eyerec ${OpenCV_LIBS})
