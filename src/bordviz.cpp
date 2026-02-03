// bordviz_gl.cpp
// OpenGL projector-friendly audio visualizer for .wav files.
//
// Usage:
//   ./bordviz myfile.wav
//
// Notes:
// - This adapts the original TUI visualizer logic, but renders to an OpenGL window
//   (great for HDMI → projector).
//
// Build (Linux, GLFW + GLAD):
//   1) Install GLFW dev package
//        Debian/Ubuntu:  sudo apt-get install libglfw3-dev
//        Fedora:         sudo dnf install glfw-devel
//   2) Add GLAD to your project 
//          - Put glad.c somewhere and include <glad/glad.h>
//   3) Build with CMake 

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>     // fork, execlp
#include <sys/types.h>
#include <sys/wait.h>

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#ifdef ENABLE_VIZ_PARALLEL
  #include <omp.h>
  #define VIZ_PAR_FOR _Pragma("omp parallel for")
#else
  #define VIZ_PAR_FOR
#endif

static bool g_viz_bench_mode = false;

// -------------------- Basic audio buffer --------------------

struct Buffer {
  std::vector<double> samples;  // mono, normalized to [-1, 1]
  int sample_rate = 44100;
};

[[noreturn]] static void die(const std::string& msg) {
  std::cerr << "error: " << msg << "\n";
  std::exit(1);
}

// -------------------- Minimal WAV loader (16-bit PCM) --------------------

static uint32_t read_u32_le(std::ifstream& in) {
  uint8_t b[4];
  in.read(reinterpret_cast<char*>(b), 4);
  if (!in) die("failed to read u32 from WAV");
  return uint32_t(b[0]) |
         (uint32_t(b[1]) << 8) |
         (uint32_t(b[2]) << 16) |
         (uint32_t(b[3]) << 24);
}

static uint16_t read_u16_le(std::ifstream& in) {
  uint8_t b[2];
  in.read(reinterpret_cast<char*>(b), 2);
  if (!in) die("failed to read u16 from WAV");
  return uint16_t(b[0]) | (uint16_t(b[1]) << 8);
}

static Buffer load_wav_16_mono(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) die("could not open input WAV file: " + path);

  char riff[4];
  in.read(riff, 4);
  if (std::string(riff, 4) != "RIFF") die("not a RIFF file");

  (void)read_u32_le(in);  // chunk size
  char wave[4];
  in.read(wave, 4);
  if (std::string(wave, 4) != "WAVE") die("not a WAVE file");

  uint16_t audioFormat = 0;
  uint16_t numChannels = 0;
  uint32_t sampleRate = 0;
  uint16_t bitsPerSample = 0;
  std::streampos dataPos = 0;
  uint32_t dataSize = 0;

  while (in && (!dataPos || !bitsPerSample)) {
    char idChars[4];
    in.read(idChars, 4);
    if (!in) break;
    std::string id(idChars, 4);
    uint32_t chunkSize = read_u32_le(in);

    if (id == "fmt ") {
      audioFormat = read_u16_le(in);
      numChannels = read_u16_le(in);
      sampleRate = read_u32_le(in);
      (void)read_u32_le(in);  // byteRate
      (void)read_u16_le(in);  // blockAlign
      bitsPerSample = read_u16_le(in);
      if (chunkSize > 16) {
        in.seekg(chunkSize - 16, std::ios::cur);
      }
    } else if (id == "data") {
      dataPos = in.tellg();
      dataSize = chunkSize;
      in.seekg(chunkSize, std::ios::cur);
    } else {
      in.seekg(chunkSize, std::ios::cur);
    }
  }

  if (!dataPos) die("no data chunk found in WAV file");
  if (audioFormat != 1) die("unsupported WAV: only PCM supported");
  if (bitsPerSample != 16) die("unsupported WAV: only 16-bit supported");
  if (numChannels != 1 && numChannels != 2)
    die("unsupported WAV: only mono or stereo supported");

  in.clear();
  in.seekg(dataPos);

  const size_t totalSamples = dataSize / (bitsPerSample / 8);
  const size_t frames = totalSamples / numChannels;

  std::vector<double> samples(frames);
  for (size_t i = 0; i < frames; ++i) {
    double mono = 0.0;
    for (int ch = 0; ch < numChannels; ++ch) {
      uint16_t u = read_u16_le(in);
      int16_t s = static_cast<int16_t>(u);
      mono += static_cast<double>(s) / 32768.0;
    }
    mono /= static_cast<double>(numChannels);
    samples[i] = mono;
  }

  Buffer buf;
  buf.samples = std::move(samples);
  buf.sample_rate = static_cast<int>(sampleRate);
  return buf;
}

// -------------------- Launch ffplay in the background --------------------

static pid_t launch_ffplay(const std::string& path) {
  pid_t pid = fork();
  if (pid < 0) {
    std::perror("fork");
    return -1;
  }

  if (pid == 0) {
    execlp("ffplay", "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
           path.c_str(), (char*)nullptr);
    std::perror("execlp ffplay");
    _exit(1);
  }
  return pid;
}

// -------------------- Math helpers --------------------

static void hsv_to_rgb(double h, double s, double v, double& r, double& g, double& b) {
  h = h - std::floor(h);
  if (h < 0.0) h += 1.0;
  s = std::clamp(s, 0.0, 1.0);
  v = std::clamp(v, 0.0, 1.0);

  if (s <= 1e-6) {
    r = g = b = v;
    return;
  }

  double hh = h * 6.0;
  int i = static_cast<int>(std::floor(hh));
  double ff = hh - i;
  double p = v * (1.0 - s);
  double q = v * (1.0 - s * ff);
  double t = v * (1.0 - s * (1.0 - ff));

  switch (i) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
  }
}

// -------------------- FFT --------------------

static void fft_inplace(std::vector<std::complex<double>>& a) {
  const int n = static_cast<int>(a.size());
  if (n <= 1) return;

  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }

  for (int len = 2; len <= n; len <<= 1) {
    const double ang = -2.0 * M_PI / len;
    std::complex<double> wlen(std::cos(ang), std::sin(ang));
    for (int i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      for (int j = 0; j < len / 2; ++j) {
        std::complex<double> u = a[i + j];
        std::complex<double> v = a[i + j + len / 2] * w;
        a[i + j] = u + v;
        a[i + j + len / 2] = u - v;
        w *= wlen;
      }
    }
  }
}

// -------------------- Visual modes & scene params (same as TUI) --------------------

enum class VisualMode {
  Neon = 0,
  Polygon = 1,
  OscXY = 2,
  Count
};

static VisualMode current_mode = VisualMode::Neon;
static int frames_in_mode = 0;

static std::mt19937 rng;
static bool rng_init = false;

static VisualMode random_mode(VisualMode except) {
  int ex = static_cast<int>(except);
  std::uniform_int_distribution<int> dist(0, static_cast<int>(VisualMode::Count) - 1);
  int m;
  do { m = dist(rng); } while (m == ex);
  return static_cast<VisualMode>(m);
}

struct SceneParams {
  int neon_segments;
  int polygon_segments;
  double room_repeat;
  double ring_freq;
  double rotation_scale;
  double z_scale;
  double color_speed;
  double bar_strength;
  double palette_shift;
};

static SceneParams scene;
static bool scene_init = false;

static double rand01() {
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  return dist(rng);
}

static int rand_int(int lo, int hi) {
  std::uniform_int_distribution<int> dist(lo, hi);
  return dist(rng);
}

static void randomize_scene() {
  int s = rand_int(10, 36);
  if (s % 2 != 0) s++;
  scene.neon_segments = s;

  int p = rand_int(6, 14);
  if (p % 2 != 0) p++;
  scene.polygon_segments = p;

  scene.room_repeat = 2.0 + rand01() * 4.0;
  scene.ring_freq = 8.0 + rand01() * 16.0;
  scene.rotation_scale = 0.6 + rand01() * 1.4;
  scene.z_scale = 0.6 + rand01() * 1.4;
  scene.color_speed = 0.01 + rand01() * 0.04;
  scene.bar_strength = 0.8 + rand01() * 2.0;
  scene.palette_shift = rand01();
}

// -------------------- OpenGL helpers --------------------

static GLuint compile_shader(GLenum type, const char* src) {
  GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, nullptr);
  glCompileShader(s);
  GLint ok = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    GLint len = 0;
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
    std::string log(len, '\0');
    glGetShaderInfoLog(s, len, nullptr, log.data());
    die(std::string("shader compile failed: ") + log);
  }
  return s;
}

static GLuint link_program(GLuint vs, GLuint fs) {
  GLuint p = glCreateProgram();
  glAttachShader(p, vs);
  glAttachShader(p, fs);
  glLinkProgram(p);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) {
    GLint len = 0;
    glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
    std::string log(len, '\0');
    glGetProgramInfoLog(p, len, nullptr, log.data());
    die(std::string("program link failed: ") + log);
  }
  return p;
}

// -------------------- Core visualizer (fills a pixel buffer) --------------------

struct VizConfig {
  int grid_w = 160;  // logical "cells" horizontally
  int grid_h = 90;   // logical "cells" vertically
  int num_bars = 64;
  int frame_samples = 1024;
};

// Renders into rgb_texels (size = grid_w * grid_h * 3)
static void visualize_to_texture(const Buffer& buf, const VizConfig& cfg, GLFWwindow* win,
                                 std::vector<uint8_t>& rgb_texels, double& out_frame_ms) {
  if (buf.samples.empty()) return;

  if (!rng_init) {
    std::random_device rd;
    rng.seed(rd());
    rng_init = true;
  }
  if (!scene_init) {
    randomize_scene();
    scene_init = true;
  }

  const int ROWS = std::max(32, cfg.grid_h);
  const int COLS = std::max(32, cfg.grid_w);
  const int NUM_BARS = cfg.num_bars;
  const int FRAME_SAMPLES = cfg.frame_samples;
  const int hop = FRAME_SAMPLES;
  const double frame_ms = 1000.0 * FRAME_SAMPLES / buf.sample_rate;
  out_frame_ms = frame_ms;

  // Hann window
  std::vector<double> window(FRAME_SAMPLES);
  for (int i = 0; i < FRAME_SAMPLES; ++i) {
    window[i] = 0.5 * (1.0 - std::cos(2.0 * M_PI * i / (FRAME_SAMPLES - 1)));
  }

  std::vector<double> band_energy(NUM_BARS);
  static std::vector<double> smoothed;
  static bool smoothed_init = false;
  if (!smoothed_init || (int)smoothed.size() != NUM_BARS) {
    smoothed.assign(NUM_BARS, 0.0);
    smoothed_init = true;
  }

  static double running_max = 1e-3;
  static double energy_avg = 0.0;

  const double TWO_PI = 2.0 * M_PI;
  const double cx = (COLS - 1) / 2.0;
  const double cy = (ROWS - 1) / 2.0;
  const double max_r = std::sqrt(cx * cx + cy * cy);

  static double angle_offset = 0.0;
  static double z_phase = 0.0;
  static double color_phase = 0.0;

  static std::vector<double> trail;
  static int trail_rows = -1;
  static int trail_cols = -1;
  if (trail_rows != ROWS || trail_cols != COLS) {
    trail.assign(ROWS * COLS, 0.0);
    trail_rows = ROWS;
    trail_cols = COLS;
  }

  static std::vector<double> intensity;
  static std::vector<double> hue_buf;
  static int buf_rows = -1;
  static int buf_cols = -1;
  if (buf_rows != ROWS || buf_cols != COLS) {
    intensity.assign(ROWS * COLS, 0.0);
    hue_buf.assign(ROWS * COLS, 0.0);
    buf_rows = ROWS;
    buf_cols = COLS;
  }

  std::vector<double> xy_canvas;
  rgb_texels.assign(ROWS * COLS * 3, 0);

  for (size_t pos = 0; pos + (size_t)FRAME_SAMPLES <= buf.samples.size(); pos += hop) {
    if (glfwWindowShouldClose(win)) return;
    glfwPollEvents();

    // ESC to quit
    if (glfwGetKey(win, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
      glfwSetWindowShouldClose(win, GLFW_TRUE);
      return;
    }

    // frame build
    std::vector<std::complex<double>> frame(FRAME_SAMPLES);
    std::vector<double> frame_raw(FRAME_SAMPLES);
    for (int i = 0; i < FRAME_SAMPLES; ++i) {
      double s = buf.samples[pos + i];
      frame_raw[i] = s;
      frame[i] = std::complex<double>(s * window[i], 0.0);
    }

    fft_inplace(frame);

    const int n_freq = FRAME_SAMPLES / 2;
    std::fill(band_energy.begin(), band_energy.end(), 0.0);
    int bins_per_band = n_freq / NUM_BARS;
    if (bins_per_band <= 0) bins_per_band = 1;

    for (int band = 0; band < NUM_BARS; ++band) {
      int start_bin = band * bins_per_band;
      int end_bin = std::min(start_bin + bins_per_band, n_freq);
      double sum = 0.0;
      int count = 0;
      for (int k = start_bin; k < end_bin; ++k) {
        double mag2 = std::norm(frame[k]);
        sum += mag2;
        ++count;
      }
      band_energy[band] = (count > 0) ? (sum / count) : 0.0;
    }

    // smoothing
    const double alpha = 0.2;
    for (int b = 0; b < NUM_BARS; ++b) {
      smoothed[b] = (1.0 - alpha) * smoothed[b] + alpha * band_energy[b];
    }

    double frame_max = *std::max_element(smoothed.begin(), smoothed.end());
    running_max = std::max(running_max * 0.995, frame_max);
    if (running_max < 1e-6) running_max = 1e-6;

    std::vector<double> intensities(NUM_BARS);
    for (int b = 0; b < NUM_BARS; ++b) {
      double v = smoothed[b] / running_max;
      v = std::clamp(v, 0.0, 10.0);
      v = std::log1p(3.0 * v) / std::log1p(3.0);
      intensities[b] = v;
    }

    double frame_energy = std::accumulate(intensities.begin(), intensities.end(), 0.0) / NUM_BARS;
    const double energy_alpha = 0.05;
    energy_avg = (1.0 - energy_alpha) * energy_avg + energy_alpha * frame_energy;

    double energy_delta = std::max(0.0, frame_energy - energy_avg);
    double burst = std::clamp(energy_delta * 8.0, 0.0, 3.0);
    double burst_gain = 0.7 + burst;

    // phases
    angle_offset += 0.03 * scene.rotation_scale * (0.7 + 0.5 * frame_energy);
    if (angle_offset > TWO_PI) angle_offset -= TWO_PI;

    z_phase += 0.07 * scene.z_scale * (0.8 + frame_energy);
    if (z_phase > 1000.0) z_phase -= 1000.0;

    color_phase += scene.color_speed;
    if (color_phase > TWO_PI) color_phase -= TWO_PI;

    int segments_for_mode = 16;
    switch (current_mode) {
      case VisualMode::Neon: segments_for_mode = scene.neon_segments; break;
      case VisualMode::Polygon: segments_for_mode = scene.polygon_segments; break;
      case VisualMode::OscXY: segments_for_mode = 12; break;
      default: segments_for_mode = 16; break;
    }
    double SEG_ANGLE = TWO_PI / segments_for_mode;

    // trail decay
    const double TRAIL_DECAY = 0.90;
    int total_cells = ROWS * COLS;
    VIZ_PAR_FOR
    for (int i = 0; i < total_cells; ++i) {
      trail[i] *= TRAIL_DECAY;
    }

    // OscXY canvas
    if (current_mode == VisualMode::OscXY) {
      xy_canvas.assign(ROWS * COLS, 0.0);
      int lag = FRAME_SAMPLES / 8;
      if (lag < 1) lag = 1;
      int n_pts = FRAME_SAMPLES - lag;
      int step = 2;
      double scale = 0.7 + 0.6 * burst_gain;

      for (int i = 0; i < n_pts; i += step) {
        double xval = std::clamp(frame_raw[i], -1.0, 1.0);
        double yval = std::clamp(frame_raw[i + lag], -1.0, 1.0);
        double x_norm = 0.5 + 0.5 * xval * scale;
        double y_norm = 0.5 + 0.5 * yval * scale;
        x_norm = std::clamp(x_norm, 0.0, 1.0);
        y_norm = std::clamp(y_norm, 0.0, 1.0);
        int x = static_cast<int>(x_norm * (COLS - 1));
        int y = static_cast<int>(y_norm * (ROWS - 1));
        int idx = y * COLS + x;
        double mag = std::min(1.0, std::abs(xval) + std::abs(yval));
        xy_canvas[idx] = std::max(xy_canvas[idx], mag);
      }

      // quick blur
      std::vector<double> blurred = xy_canvas;
      auto idx2 = [&](int r, int c) { return r * COLS + c; };
      for (int r = 1; r < ROWS - 1; ++r) {
        for (int c = 1; c < COLS - 1; ++c) {
          double sum = 0.0;
          for (int dr = -1; dr <= 1; ++dr)
            for (int dc = -1; dc <= 1; ++dc)
              sum += xy_canvas[idx2(r + dr, c + dc)];
          blurred[idx2(r, c)] = sum / 9.0;
        }
      }
      xy_canvas.swap(blurred);
    }

    // compute per-cell intensity + hue
    VIZ_PAR_FOR
    for (int row = 0; row < ROWS; ++row) {
      for (int col = 0; col < COLS; ++col) {
        const int idx = row * COLS + col;

        double dx = col - cx;
        double dy = row - cy;
        double r = std::sqrt(dx * dx + dy * dy);
        double r_norm = r / max_r;
        r_norm = std::clamp(r_norm, 0.0, 1.0);

        double v_new = 0.0;
        double hue = 0.0;

        if (current_mode == VisualMode::OscXY) {
          double v_xy = (idx < (int)xy_canvas.size()) ? xy_canvas[idx] : 0.0;
          v_new = v_xy * burst_gain;
          hue = (static_cast<double>(col) / COLS) + color_phase / TWO_PI +
                0.3 * (static_cast<double>(row) / ROWS) + scene.palette_shift;
          hue -= std::floor(hue);
        } else {
          double angle = std::atan2(dy, dx) + angle_offset;
          angle = std::fmod(angle, TWO_PI);
          if (angle < 0.0) angle += TWO_PI;

          double local = std::fmod(angle, SEG_ANGLE);
          if (local > SEG_ANGLE / 2.0) local = SEG_ANGLE - local;

          double a_norm = (SEG_ANGLE > 0.0) ? (local / (SEG_ANGLE / 2.0)) : 0.0;
          a_norm = std::clamp(a_norm, 0.0, 1.0);

          int band = static_cast<int>(a_norm * (NUM_BARS - 1));
          band = std::clamp(band, 0, NUM_BARS - 1);
          double base = intensities[band];

          double depth_coord = r_norm * scene.room_repeat - z_phase;
          double depth_frac = depth_coord - std::floor(depth_coord);
          double room_wave = 0.5 + 0.5 * std::cos(2.0 * M_PI * depth_frac);
          double radial_gain = 0.6 + 0.4 * (1.0 - r_norm);

          if (current_mode == VisualMode::Neon) {
            double v_kaleid = base * room_wave * radial_gain;
            double bar_center_factor = 1.0 - a_norm;
            bar_center_factor = std::clamp(bar_center_factor, 0.0, 1.0);
            bar_center_factor *= bar_center_factor;
            double bar_radial = 1.0 - r_norm;
            bar_radial = std::max(0.0, bar_radial);
            double v_bars = base * bar_center_factor * bar_radial * scene.bar_strength;
            v_new = (v_kaleid + v_bars) * burst_gain;
          } else if (current_mode == VisualMode::Polygon) {
            int poly_sides = scene.polygon_segments / 2;
            if (poly_sides < 3) poly_sides = 3;
            double poly = std::cos(poly_sides * angle + 0.7 * z_phase);
            poly = std::abs(poly);
            poly = std::pow(poly, 6.0);
            double ring_wave = 0.5 + 0.5 * std::cos(scene.ring_freq * r_norm - 4.0 * z_phase);
            double edge_gain = 0.5 + 0.5 * poly;
            v_new = base * ring_wave * edge_gain * (0.8 + radial_gain) * burst_gain;
          }

          hue = (static_cast<double>(band) / NUM_BARS) + 0.2 * depth_frac + scene.palette_shift;
          hue -= std::floor(hue);
        }

        double v_trail = trail[idx];
        double v = std::max(v_trail, v_new);
        trail[idx] = v;

        intensity[idx] = v;
        hue_buf[idx] = hue;
      }
    }

    // Convert to RGB texels
    const double THRESH_SOLID = 0.12;
    const double THRESH_DOT = 0.03;

    VIZ_PAR_FOR
    for (int row = 0; row < ROWS; ++row) {
      for (int col = 0; col < COLS; ++col) {
        const int idx = row * COLS + col;
        double v = intensity[idx];
        double hue = hue_buf[idx];

        double r, g, b;
        if (v > THRESH_SOLID) {
          hsv_to_rgb(hue, 1.0, std::clamp(v, 0.0, 1.0), r, g, b);
        } else if (v > THRESH_DOT) {
          hsv_to_rgb(hue, 0.5, std::clamp(v, 0.0, 0.7), r, g, b);
        } else {
          r = g = b = 0.0;
        }

        int out = (idx * 3);
        rgb_texels[out + 0] = static_cast<uint8_t>(std::clamp(r, 0.0, 1.0) * 255.0);
        rgb_texels[out + 1] = static_cast<uint8_t>(std::clamp(g, 0.0, 1.0) * 255.0);
        rgb_texels[out + 2] = static_cast<uint8_t>(std::clamp(b, 0.0, 1.0) * 255.0);
      }
    }

    // Mode/scene switching (same logic)
    frames_in_mode++;
    bool switch_mode = false;
    bool switch_scene = false;
    if (frames_in_mode > 40 && burst > 1.2) {
      double r = rand01();
      if (r < 0.5) switch_scene = true;
      else switch_mode = true;
    } else if (frames_in_mode > 240) {
      double r = rand01();
      if (r < 0.03) switch_scene = true;
      else if (r < 0.06) switch_mode = true;
    }

    if (switch_mode) {
      current_mode = random_mode(current_mode);
      frames_in_mode = 0;
      switch_scene = true;
    }
    if (switch_scene) {
      randomize_scene();
    }

    // pacing
    if (!g_viz_bench_mode) {
      std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(frame_ms)));
    }
    // NOTE: caller uploads rgb_texels into GL texture each frame.
    return; // produce ONE frame per call (main loop calls repeatedly)
  }
}

// -------------------- main --------------------

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " file.wav\n";
    return 1;
  }

  if (std::getenv("BORD_VIZ_BENCH")) {
    g_viz_bench_mode = true;
  }

  std::string path = argv[1];
  Buffer buf = load_wav_16_mono(path);
  std::cerr << "Loaded " << buf.samples.size() << " samples @ " << buf.sample_rate << " Hz\n";

  // Start audio playback via ffplay (optional)
  pid_t child = -1;
  if (!g_viz_bench_mode) {
    child = launch_ffplay(path);
    if (child < 0) {
      std::cerr << "warning: could not launch ffplay; running visualizer only\n";
    }
  }

  // -------------------- OpenGL window --------------------
  if (!glfwInit()) die("failed to init GLFW");

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

  // Start windowed; you can press F for fullscreen toggle
  int win_w = 1280;
  int win_h = 720;
  GLFWwindow* window = glfwCreateWindow(win_w, win_h, "bordviz_gl", nullptr, nullptr);
  if (!window) die("failed to create GLFW window");
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);

  if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
    die("failed to init GLAD");
  }

  // Fullscreen toggle state
  bool is_fullscreen = false;
  int saved_x = 100, saved_y = 100, saved_w = win_w, saved_h = win_h;
  bool f_was_down = false;

  // Shader: fullscreen quad sampling our texture
  const char* vs_src = R"GLSL(
    #version 330 core
    layout(location=0) in vec2 aPos;
    layout(location=1) in vec2 aUV;
    out vec2 vUV;
    void main(){
      vUV = aUV;
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  )GLSL";
  const char* fs_src = R"GLSL(
    #version 330 core
    in vec2 vUV;
    out vec4 FragColor;
    uniform sampler2D uTex;
    void main(){
      vec3 c = texture(uTex, vUV).rgb;
      FragColor = vec4(c, 1.0);
    }
  )GLSL";

  GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
  GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
  GLuint prog = link_program(vs, fs);
  glDeleteShader(vs);
  glDeleteShader(fs);

  // Quad geometry
  float quad[] = {
    // pos      // uv
    -1.f, -1.f,  0.f, 0.f,
     1.f, -1.f,  1.f, 0.f,
     1.f,  1.f,  1.f, 1.f,
    -1.f,  1.f,  0.f, 1.f,
  };
  unsigned int idx[] = { 0, 1, 2, 2, 3, 0 };

  GLuint vao=0, vbo=0, ebo=0;
  glGenVertexArrays(1, &vao);
  glGenBuffers(1, &vbo);
  glGenBuffers(1, &ebo);
  glBindVertexArray(vao);
  glBindBuffer(GL_ARRAY_BUFFER, vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
  glBindVertexArray(0);

  // Create a GL texture for our RGB frame
  VizConfig cfg;
  const int TEX_W = cfg.grid_w;
  const int TEX_H = cfg.grid_h;

  GLuint tex = 0;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, TEX_W, TEX_H, 0, GL_RGB, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

  std::vector<uint8_t> rgb;
  rgb.reserve(TEX_W * TEX_H * 3);

  // Drive frames off the audio buffer position
  const int FRAME_SAMPLES = cfg.frame_samples;
  const int hop = FRAME_SAMPLES;
  size_t pos = 0;
  double frame_ms = 0.0;

  // Frame loop
  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();

    // Fullscreen toggle with 'F'
    bool f_down = (glfwGetKey(window, GLFW_KEY_F) == GLFW_PRESS);
    if (f_down && !f_was_down) {
      is_fullscreen = !is_fullscreen;
      if (is_fullscreen) {
        glfwGetWindowPos(window, &saved_x, &saved_y);
        glfwGetWindowSize(window, &saved_w, &saved_h);
        GLFWmonitor* mon = glfwGetPrimaryMonitor();
        const GLFWvidmode* mode = glfwGetVideoMode(mon);
        glfwSetWindowMonitor(window, mon, 0, 0, mode->width, mode->height, mode->refreshRate);
      } else {
        glfwSetWindowMonitor(window, nullptr, saved_x, saved_y, saved_w, saved_h, 0);
      }
    }
    f_was_down = f_down;

    // If we've reached end of buffer, quit.
    if (pos + (size_t)FRAME_SAMPLES > buf.samples.size()) {
      break;
    }

    // Render exactly one frame into rgb
    Buffer view;
    view.sample_rate = buf.sample_rate;
    view.samples.assign(buf.samples.begin() + (long)pos, buf.samples.end());
    visualize_to_texture(view, cfg, window, rgb, frame_ms);

    // Upload texture
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, TEX_W, TEX_H, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());

    int fbw=0, fbh=0;
    glfwGetFramebufferSize(window, &fbw, &fbh);
    glViewport(0, 0, fbw, fbh);
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUniform1i(glGetUniformLocation(prog, "uTex"), 0);

    glBindVertexArray(vao);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);

    glfwSwapBuffers(window);

    // Advance sample position by hop
    pos += (size_t)hop;
  }

  // Cleanup
  glDeleteTextures(1, &tex);
  glDeleteProgram(prog);
  glDeleteBuffers(1, &ebo);
  glDeleteBuffers(1, &vbo);
  glDeleteVertexArrays(1, &vao);

  glfwDestroyWindow(window);
  glfwTerminate();

  if (child > 0) {
    int status = 0;
    waitpid(child, &status, WNOHANG);
  }

  return 0;
}

