// Corre PuRe o PuReST (implementacion de referencia de T. Santini, github.com/tcsantini/eyerec,
// licencia no comercial) sobre un video y escribe una linea por cuadro:
//   f,x,y,ancho,alto,angulo,confianza,ms
// uso: correr_pure <pure|purest> <video> [x y w h]   (recorte opcional; las coordenadas
//      de salida son de la imagen completa)
#include <chrono>
#include <iostream>
#include <memory>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "eyerec/PuRe.hpp"
#include "eyerec/PuReST.hpp"
#include "eyerec/TrackingByDetection.hpp"

int main(int argc, char* argv[])
{
    if (argc != 3 && argc != 7) {
        std::cerr << "uso: " << argv[0] << " <pure|purest> <video> [x y w h]\n";
        return 1;
    }
    std::string alg = argv[1];
    std::unique_ptr<PupilTrackingMethod> metodo;
    if (alg == "pure")
        metodo = std::make_unique<TrackingByDetection<PuRe>>();
    else if (alg == "purest")
        metodo = std::make_unique<PuReST>();
    else {
        std::cerr << "algoritmo desconocido\n";
        return 1;
    }
    cv::VideoCapture cap(argv[2]);
    if (!cap.isOpened()) {
        std::cerr << "no abre " << argv[2] << "\n";
        return 1;
    }
    cv::Rect rec;
    if (argc == 7) rec = cv::Rect(atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
    cv::Mat bgr, gris;
    TrackingParameters params;
    std::cout << "f,x,y,ancho,alto,angulo,confianza,ms\n";
    for (int f = 0;; f++) {
        cap >> bgr;
        if (bgr.empty()) break;
        if (bgr.channels() == 3)
            cv::cvtColor(bgr, gris, cv::COLOR_BGR2GRAY);
        else
            gris = bgr;
        cv::Mat ojo = rec.area() > 0 ? gris(rec).clone() : gris;
        // marca de tiempo sintetica a 95 cuadros/s: algunos contenedores no la traen
        Timestamp t = static_cast<Timestamp>(f * 1000.0 / 95.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        Pupil p = metodo->detectAndTrack(t, ojo, params);
        double ms = 1e-6 * std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now() - t0).count();
        std::cout << f << "," << p.center.x + rec.x << "," << p.center.y + rec.y << "," << p.size.width << "," << p.size.height
                  << "," << p.angle << "," << p.confidence << "," << ms << "\n";
    }
    return 0;
}
