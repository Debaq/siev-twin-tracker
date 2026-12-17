// PuReST (o PuRe) en vivo con la mascara: abre la camara, sigue los dos ojos y lo muestra.
// Implementacion de referencia de T. Santini (github.com/tcsantini/eyerec, licencia no comercial).
//
// uso: vivo_pure [purest|pure] [/dev/videoN] [carpeta_salida]
//   en vez de /dev/videoN se puede dar un archivo de video (p. ej. el .mjpeg de vivo_siev): se procesan
//   todos los cuadros y el CSV <carpeta>/<alg>_<nombre>.csv se escribe solo (f = indice del cuadro).
//   sin dispositivo busca la camara de la mascara ("GS CAM") en /sys/class/video4linux.
//   Pide MJPEG 960x540 a 120 cuadros/s (otro modo: MODO=640x400@210); cada mitad de la imagen es un ojo.
// teclas (en la terminal, no en la ventana): g = grabar / parar (video .mjpeg tal como lo manda la
//         camara + .csv por cuadro en la carpeta de salida), f = foto de la vista, q = salir. La vista se muestra con ffplay (el OpenCV 4
//         que compila eyerec no trae ventanas).
// CSV: f,t_ms,ojo,x,y,ancho,alto,angulo,confianza,ms   (marca = confianza > 0,66, como en el paper)
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <memory>
#include <string>
#include <termios.h>
#include <unistd.h>
#include <poll.h>
#include <atomic>
#include <csignal>
#include <mutex>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "eyerec/PuRe.hpp"
#include "eyerec/PuReST.hpp"
#include "eyerec/TrackingByDetection.hpp"

namespace fs = std::filesystem;
using reloj = std::chrono::steady_clock;

static std::string buscar_mascara()
{
    for (auto& e : fs::directory_iterator("/sys/class/video4linux")) {
        std::ifstream f(e.path() / "name");
        std::string nombre;
        std::getline(f, nombre);
        std::string dev = "/dev/" + e.path().filename().string();
        if (nombre.find("GS CAM") != std::string::npos) {
            // la primera interfaz de captura de la camara (la otra es de metadatos)
            std::ifstream idx(e.path() / "index");
            int i = -1;
            idx >> i;
            if (i == 0) return dev;
        }
    }
    return "";
}

static std::unique_ptr<PupilTrackingMethod> crear(const std::string& alg)
{
    if (alg == "pure") return std::make_unique<TrackingByDetection<PuRe>>();
    return std::make_unique<PuReST>();
}

// terminal sin eco ni espera de Enter, para leer g / q sin bloquear
struct Teclado {
    termios antes{};
    bool ok = false;
    Teclado() { if (isatty(0) && tcgetattr(0, &antes) == 0) { termios t = antes; t.c_lflag &= ~(ICANON | ECHO); tcsetattr(0, TCSANOW, &t); ok = true; } }
    ~Teclado() { if (ok) tcsetattr(0, TCSANOW, &antes); }
    int leer() { pollfd p{0, POLLIN, 0}; char c; return (ok && poll(&p, 1, 0) > 0 && read(0, &c, 1) == 1) ? c : -1; }
};

static std::string ahora()
{
    char b[32];
    std::time_t t = std::time(nullptr);
    std::strftime(b, sizeof b, "%Y%m%d_%H%M%S", std::localtime(&t));
    return b;
}

int main(int argc, char* argv[])
{
    std::string alg = argc > 1 ? argv[1] : "purest";
    if (alg != "purest" && alg != "pure") {
        std::cerr << "uso: " << argv[0] << " [purest|pure] [/dev/videoN] [carpeta_salida]\n";
        return 1;
    }
    std::string dev = argc > 2 && argv[2][0] ? argv[2] : buscar_mascara();
    std::string salida = argc > 3 ? argv[3] : "capturas_" + alg;
    if (dev.empty()) {
        std::cerr << "no encuentro la mascara (\"GS CAM\"). Conectala o pasa el dispositivo: "
                  << argv[0] << " " << alg << " /dev/videoN\n";
        return 1;
    }
    std::signal(SIGPIPE, SIG_IGN);  // si se cierra la ventana de ffplay, salir ordenado (cierra la grabacion)
    // un archivo de video tambien sirve (para probar sin la mascara o repasar una grabacion)
    bool es_camara = dev.rfind("/dev/", 0) == 0;
    cv::VideoCapture cap = es_camara ? cv::VideoCapture(dev, cv::CAP_V4L2) : cv::VideoCapture(dev);
    if (!cap.isOpened()) {
        std::cerr << "no abre " << dev << "\n";
        return 1;
    }
    if (es_camara) {
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        int mw = 960, mh = 540, mf = 120;
        if (const char* m = std::getenv("MODO")) std::sscanf(m, "%dx%d@%d", &mw, &mh, &mf);
        cap.set(cv::CAP_PROP_FRAME_WIDTH, mw);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, mh);
        cap.set(cv::CAP_PROP_FPS, mf);
        std::cerr << "modo pedido " << mw << "x" << mh << "@" << mf << ", la camara da "
                  << cap.get(cv::CAP_PROP_FRAME_WIDTH) << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << "@" << cap.get(cv::CAP_PROP_FPS) << "\n";
        cap.set(cv::CAP_PROP_BUFFERSIZE, 4);
        // JPEG crudo de la camara: se decodifica directo a gris (mas rapido) y se graba tal cual
        cap.set(cv::CAP_PROP_CONVERT_RGB, 0);
    }
    int W = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH), H = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    std::cerr << dev << ": " << W << "x" << H << " a " << cap.get(cv::CAP_PROP_FPS) << " cuadros/s, " << alg << "\n";

    // un seguidor por ojo: PuReST guarda estado entre cuadros
    std::unique_ptr<PupilTrackingMethod> met[2] = {crear(alg), crear(alg)};
    const char* nom[2] = {"od", "oi"};  // el OD sale a la izquierda de la imagen
    TrackingParameters params;

    // vista en otro hilo: toma el ultimo cuadro listo y lo manda a ffplay a ~30/s; la captura nunca espera
    std::mutex mtx;
    cv::Mat vista_lista;
    std::atomic<bool> fin{false}, ventana_cerrada{false};
    std::thread hilo_vista;
    bool hilo_iniciado = false;
    auto iniciar_vista = [&](int w, int h) {
        std::string cmd = "ffplay -loglevel error -window_title 'SIEV - " + alg + " en vivo' -f rawvideo -pixel_format bgr24 "
                          "-video_size " + std::to_string(w) + "x" + std::to_string(h) + " -framerate 30 -fflags nobuffer -autoexit -i - 2>/dev/null";
        hilo_vista = std::thread([&, cmd] {
            FILE* ffplay = popen(cmd.c_str(), "w");
            if (!ffplay) { ventana_cerrada = true; return; }
            cv::Mat m;
            while (!fin) {
                { std::lock_guard<std::mutex> l(mtx); if (!vista_lista.empty()) m = vista_lista.clone(); }
                if (!m.empty() && (fwrite(m.data, 1, m.total() * 3, ffplay) != m.total() * 3 || fflush(ffplay) != 0)) {
                    ventana_cerrada = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(33));
            }
            pclose(ffplay);
        });
        hilo_iniciado = true;
    };

    Teclado teclado;
    std::cerr << "teclas en esta terminal: g = grabar / parar, f = foto, q = salir\n";
    cv::Mat cuadro, gris, vista;
    std::ofstream csv, mjpeg;
    std::string base;
    bool grabando = false;
    long f = 0, fg = 0, marcas[2] = {0, 0};
    double ms_med[2] = {0, 0}, t_g0 = 0;
    auto t_inicio = reloj::now(), t_seg = reloj::now(), t_vista = reloj::now();
    int cuadros_seg = 0;
    double fps_real = 0;

    for (;; f++) {
        if (!cap.read(cuadro) || cuadro.empty()) {
            std::cerr << "se corto la camara (o termino el video)\n";
            break;
        }
        // con un archivo el tiempo es el del video (120 cuadros/s), no el del reloj: se procesa mas rapido
        double t_ms = es_camara ? std::chrono::duration<double, std::milli>(reloj::now() - t_inicio).count() : f * 1000.0 / 120.0;
        if (!es_camara && f == 0) {
            // archivo: el CSV de todos los cuadros se escribe solo, para comparar con SIEV sobre el mismo video
            fs::create_directories(salida);
            base = salida + "/" + alg + "_" + fs::path(dev).stem().string();
            csv.open(base + ".csv");
            csv << "f,t_ms,ojo,x,y,ancho,alto,angulo,confianza,ms\n";
            grabando = true; t_g0 = 0;
            std::cerr << "procesando todo el video -> " << base << ".csv\n";
        }
        bool crudo = cuadro.rows == 1;  // JPEG sin decodificar
        if (crudo)
            gris = cv::imdecode(cuadro, cv::IMREAD_GRAYSCALE);
        else if (cuadro.channels() == 3)
            cv::cvtColor(cuadro, gris, cv::COLOR_BGR2GRAY);
        else
            gris = cuadro;
        if (gris.empty()) continue;
        W = gris.cols; H = gris.rows;
        if (!hilo_iniciado) iniciar_vista(W, H);
        const cv::Rect zona[2] = {cv::Rect(0, 0, W / 2, H), cv::Rect(W / 2, 0, W - W / 2, H)};
        Pupil p[2];
        double ms[2];
        for (int o = 0; o < 2; o++) {
            cv::Mat ojo = gris(zona[o]).clone();
            auto t0 = reloj::now();
            p[o] = met[o]->detectAndTrack(static_cast<Timestamp>(t_ms), ojo, params);
            ms[o] = std::chrono::duration<double, std::milli>(reloj::now() - t0).count();
            ms_med[o] = 0.95 * ms_med[o] + 0.05 * ms[o];
            p[o].center.x += zona[o].x;
        }
        if (grabando) {
            if (crudo) mjpeg.write(reinterpret_cast<const char*>(cuadro.data), cuadro.total());
            for (int o = 0; o < 2; o++) {
                csv << fg << "," << t_ms - t_g0 << "," << nom[o] << "," << p[o].center.x << "," << p[o].center.y << ","
                    << p[o].size.width << "," << p[o].size.height << "," << p[o].angle << "," << p[o].confidence << ","
                    << ms[o] << "\n";
                if (p[o].confidence > 0.66) marcas[o]++;
            }
            fg++;
        }
        cuadros_seg++;
        double dt = std::chrono::duration<double>(reloj::now() - t_seg).count();
        if (dt >= 1.0) {
            fps_real = cuadros_seg / dt;
            cuadros_seg = 0;
            t_seg = reloj::now();
        }
        // dibujar ~30 veces por segundo
        if (std::chrono::duration<double, std::milli>(reloj::now() - t_vista).count() >= 33) {
            t_vista = reloj::now();
            cv::cvtColor(gris, vista, cv::COLOR_GRAY2BGR);
            cv::line(vista, {W / 2, 0}, {W / 2, H}, {90, 90, 90}, 1);
            for (int o = 0; o < 2; o++) {
                bool marca = p[o].confidence > 0.66 && p[o].center.x > zona[o].x;
                cv::Scalar c = marca ? cv::Scalar(148, 184, 0) : cv::Scalar(48, 114, 244);
                if (p[o].size.width > 0)
                    cv::ellipse(vista, cv::RotatedRect(p[o].center, p[o].size, p[o].angle), c, 2);
                if (marca) cv::drawMarker(vista, p[o].center, c, cv::MARKER_CROSS, 14, 2);
                char t[96];
                std::snprintf(t, sizeof t, "%s  conf %.2f  %.2f ms", o == 0 ? "OD" : "OI", p[o].confidence, ms_med[o]);
                cv::putText(vista, t, {zona[o].x + 10, H - 14}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {255, 255, 255}, 1, cv::LINE_AA);
            }
            char t[128];
            std::snprintf(t, sizeof t, "%s  %.0f cuadros/s", alg.c_str(), fps_real);
            cv::putText(vista, t, {10, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 1, cv::LINE_AA);
            if (grabando) {
                cv::circle(vista, {W - 22, 20}, 8, {0, 0, 230}, -1);
                std::snprintf(t, sizeof t, "REC %.1f s", (t_ms - t_g0) / 1000.0);
                cv::putText(vista, t, {W - 140, 26}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 230}, 2, cv::LINE_AA);
            }
            { std::lock_guard<std::mutex> l(mtx); vista_lista = vista.clone(); }
        }
        if (ventana_cerrada) break;
        int k = teclado.leer();
        if (k == 'q' || k == 27) break;
        if (k == 'f' && !vista.empty()) {  // foto de la vista, con las marcas
            fs::create_directories(salida);
            std::string ruta = salida + "/" + alg + "_" + ahora() + ".png";
            cv::imwrite(ruta, vista);
            std::cerr << "foto: " << ruta << "\n";
        }
        if (k == 'g') {
            if (!grabando) {
                fs::create_directories(salida);
                base = salida + "/" + alg + "_" + ahora();
                if (crudo) mjpeg.open(base + ".mjpeg", std::ios::binary);
                csv.open(base + ".csv");
                csv << "f,t_ms,ojo,x,y,ancho,alto,angulo,confianza,ms\n";
                fg = 0; marcas[0] = marcas[1] = 0; grabando = true; t_g0 = t_ms;
                std::cerr << "grabando en " << base << (crudo ? ".{mjpeg,csv}" : ".csv (el video de entrada no se copia)") << "\n";
            } else {
                grabando = false;
                if (mjpeg.is_open()) mjpeg.close();
                csv.close();
                std::cerr << "listo: " << fg << " cuadros (" << (t_ms - t_g0 > 0 ? 1000.0 * fg / (t_ms - t_g0) : 0)
                          << " cuadros/s); con marca OD " << (fg ? 100 * marcas[0] / fg : 0)
                          << " %, OI " << (fg ? 100 * marcas[1] / fg : 0) << " %\n";
            }
        }
    }
    if (grabando) {
        if (mjpeg.is_open()) mjpeg.close();
        csv.close();
        std::cerr << "listo: " << fg << " cuadros en " << base << "\n";
    }
    fin = true;
    if (hilo_iniciado) hilo_vista.join();
    return 0;
}
