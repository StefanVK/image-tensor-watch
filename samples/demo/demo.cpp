// Image & Tensor Watch demo / end-to-end test program.
// Build (Developer Command Prompt): build.cmd   -> build\demo.exe
// Debug with the "demo (cppvsdbg)" launch configuration; stop at the BREAK lines.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// --- 1. A custom image type described by demo.natvis (Image Watch scheme, runtime pixel type) ---
enum class PixType : int { U8 = 0, U16 = 1, F32 = 2, F64 = 3, I16 = 4 };

struct Image {
  PixType type;
  int channels;
  int width;
  int height;
  int stride;  // bytes
  void* data;
};

static Image makeImage(PixType t, int c, int w, int h, int pad = 0) {
  static const int sizes[] = {1, 2, 4, 8, 2};
  Image im{t, c, w, h, w * c * sizes[int(t)] + pad, nullptr};
  im.data = std::calloc(size_t(im.stride) * h, 1);
  return im;
}

template <typename T>
static T& at(Image& im, int x, int y, int c) {
  return reinterpret_cast<T*>(static_cast<char*>(im.data) + size_t(y) * im.stride)[x * im.channels + c];
}

// --- 2. A template type, natvis uses $T1/$T2 ---
template <typename T, int C>
struct Tensor {
  int w;
  int h;
  T* pixels;
};

// --- 3. NV12 frame (natvis [channels] = NV12) ---
struct Nv12Frame {
  int w;
  int h;
  uint8_t* luma;  // chroma plane follows the luma plane
};

// --- 4. A type described by .vscode/imagewatch.json (no natvis) ---
struct Plane {
  uint16_t* buf;
  int cols;
  int rows;
  size_t pitch;  // bytes
};

// --- 5. A struct with OpenCV cv::Mat's member layout/names (built-in descriptor) ---
namespace cv {
struct MatStep {
  size_t* p;
  size_t buf[2];
};
class Mat {
 public:
  int flags;
  int dims;
  int rows;
  int cols;
  unsigned char* data;
  MatStep step;
};
}  // namespace cv

static float halfBits(float f);

static void process(Image& img, Image& out, int iter) {
  for (int y = 0; y < img.height; ++y)
    for (int x = 0; x < img.width; ++x)
      at<float>(out, x, y, 0) = at<float>(img, x, y, 0) * float(iter + 1);
  std::printf("iteration %d\n", iter);  // BREAK2
}

int main() {
  const int W = 64, H = 48;

  Image gray = makeImage(PixType::U8, 1, W, H, 3);  // padded stride
  Image bgr = makeImage(PixType::U8, 3, W, H);
  Image depth = makeImage(PixType::U16, 1, W, H);
  Image ramp = makeImage(PixType::F32, 1, W, H);
  Image dbl = makeImage(PixType::F64, 1, W, H);
  Image signed16 = makeImage(PixType::I16, 1, W, H);
  Image result = makeImage(PixType::F32, 1, W, H);
  Image big = makeImage(PixType::F32, 1, 2048, 2048);  // 16 MB, read-throughput check
  for (int i = 0; i < 2048 * 2048; ++i) static_cast<float*>(big.data)[i] = float(i % 2048) / 2047.0f;
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      at<uint8_t>(gray, x, y, 0) = uint8_t((x * 4 + y) & 255);
      at<uint8_t>(bgr, x, y, 0) = uint8_t(x * 4);        // B
      at<uint8_t>(bgr, x, y, 1) = uint8_t(y * 5);        // G
      at<uint8_t>(bgr, x, y, 2) = uint8_t(255 - x * 4);  // R
      at<uint16_t>(depth, x, y, 0) = uint16_t(x * 1000 + y);
      at<float>(ramp, x, y, 0) = float(x) / (W - 1) * float(y) / (H - 1);
      at<double>(dbl, x, y, 0) = std::sin(x * 0.2) * std::cos(y * 0.2);
      at<int16_t>(signed16, x, y, 0) = int16_t((x - 32) * 100);
    }
  }
  at<float>(ramp, 1, 0, 0) = std::numeric_limits<float>::quiet_NaN();
  at<float>(ramp, 2, 0, 0) = std::numeric_limits<float>::infinity();

  std::vector<float> tdata(W * H * 3);
  for (int i = 0; i < W * H; ++i) {
    tdata[i * 3 + 0] = float(i % W) / W;
    tdata[i * 3 + 1] = float(i / W) / H;
    tdata[i * 3 + 2] = 0.5f;
  }
  Tensor<float, 3> tensor{W, H, tdata.data()};

  std::vector<uint8_t> nv(W * H * 3 / 2);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) nv[y * W + x] = uint8_t(16 + (x * 219) / W);
  for (int i = W * H; i < int(nv.size()); i += 2) {
    nv[i] = 90;       // U
    nv[i + 1] = 240;  // V  -> reddish
  }
  Nv12Frame frame{W, H, nv.data()};

  const size_t pitch = (W * 2 + 63) / 64 * 64 + 64;
  std::vector<uint8_t> planeMem(pitch * H);
  Plane plane{reinterpret_cast<uint16_t*>(planeMem.data()), W, H, pitch};
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) reinterpret_cast<uint16_t*>(planeMem.data() + y * pitch)[x] = uint16_t(y * 1000 + x);

  std::vector<float> matMem(W * H * 2);
  for (int i = 0; i < W * H; ++i) {
    matMem[i * 2] = float(i % W);
    matMem[i * 2 + 1] = -float(i / W);
  }
  cv::Mat mat;
  mat.flags = 0x42FF4000 | 5 | (1 << 3);  // CV_32FC2
  mat.dims = 2;
  mat.rows = H;
  mat.cols = W;
  mat.data = reinterpret_cast<unsigned char*>(matMem.data());
  mat.step.buf[0] = W * 2 * sizeof(float);
  mat.step.buf[1] = 2 * sizeof(float);
  mat.step.p = mat.step.buf;
  cv::Mat* matPtr = &mat;
  struct Holder {
    cv::Mat* mat;
    Image img;
  } holder{matPtr, bgr};

  float kernel[16][16];
  for (int y = 0; y < 16; ++y)
    for (int x = 0; x < 16; ++x) kernel[y][x] = std::exp(-((x - 7.5f) * (x - 7.5f) + (y - 7.5f) * (y - 7.5f)) / 18.0f);
  unsigned char rgbArr[8][12][3];
  for (int y = 0; y < 8; ++y)
    for (int x = 0; x < 12; ++x) {
      rgbArr[y][x][0] = uint8_t(x * 20);
      rgbArr[y][x][1] = uint8_t(y * 30);
      rgbArr[y][x][2] = 128;
    }

  // Raw buffers for @mem(...)
  const int rawW = 20, rawH = 10;
  double* raw = new double[rawW * rawH];
  for (int i = 0; i < rawW * rawH; ++i) raw[i] = i * 0.5;
  uint16_t* halfs = new uint16_t[rawW * rawH];
  for (int i = 0; i < rawW * rawH; ++i) halfs[i] = uint16_t(halfBits(float(i) / 8));

  std::printf("images ready: %p %p %p\n", (void*)&gray, (void*)&frame, (void*)matPtr);  // BREAK

  for (int iter = 0; iter < 3; ++iter) process(ramp, result, iter);

  std::free(gray.data);
  std::free(bgr.data);
  std::free(depth.data);
  std::free(ramp.data);
  std::free(dbl.data);
  std::free(signed16.data);
  std::free(result.data);
  std::free(big.data);
  delete[] raw;
  delete[] halfs;
  return 0;
}

// float -> IEEE half bits (returned in a float to keep the declaration simple; values are small ints)
static float halfBits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000;
  int32_t e = int32_t((u >> 23) & 0xff) - 127 + 15;
  uint32_t m = (u >> 13) & 0x3ff;
  if (f == 0) return float(sign);
  if (e <= 0) return float(sign);
  if (e >= 31) return float(sign | 0x7c00);
  return float(sign | (uint32_t(e) << 10) | m);
}
