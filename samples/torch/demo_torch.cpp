// libtorch sample for Image & Tensor Watch: tensors of various shapes, dtypes and memory layouts.
// Build with build.cmd (needs LIBTORCH or a Python with torch installed); the torch DLLs must be
// on PATH when running (launch.json adds ${env:LIBTORCH}/lib).
#include <ATen/ATen.h>
#include <cstdio>
#include <vector>

static float pattern(int64_t n, int64_t c, int64_t y, int64_t x) { return float(n * 1000000 + c * 10000 + y * 100 + x); }

static at::Tensor makeCHW(int64_t C, int64_t H, int64_t W) {
  at::Tensor t = at::empty({C, H, W}, at::kFloat);
  float* p = t.data_ptr<float>();
  for (int64_t c = 0; c < C; c++)
    for (int64_t y = 0; y < H; y++)
      for (int64_t x = 0; x < W; x++) *p++ = pattern(0, c, y, x);
  return t;
}

static double consume(const at::Tensor& input) {
  at::Tensor local = input.select(0, 1);
  return local.sum().item<double>(); // BREAK_FN
}

int main() {
  at::Tensor chw = makeCHW(8, 48, 64);

  at::Tensor nchw = at::empty({2, 4, 24, 32}, at::kFloat);
  {
    float* p = nchw.data_ptr<float>();
    for (int64_t n = 0; n < 2; n++)
      for (int64_t c = 0; c < 4; c++)
        for (int64_t y = 0; y < 24; y++)
          for (int64_t x = 0; x < 32; x++) *p++ = pattern(n, c, y, x);
  }

  at::Tensor hwc_u8 = at::empty({40, 60, 3}, at::kByte);
  {
    uint8_t* p = hwc_u8.data_ptr<uint8_t>();
    for (int y = 0; y < 40; y++)
      for (int x = 0; x < 60; x++)
        for (int c = 0; c < 3; c++) *p++ = uint8_t((y * 3 + x + c * 50) & 255);
  }

  at::Tensor perm = chw.permute({1, 2, 0});         // [48, 64, 8], non-contiguous
  at::Tensor sliced = chw.select(0, 3);             // [48, 64], storage offset 3*48*64
  at::Tensor stepped = chw.slice(2, 1, 64, 2);      // [8, 48, 32], x stride 2, offset 1
  at::Tensor small = chw / 1000.0f;                 // values < 87
  at::Tensor half16 = small.to(at::kHalf);
  at::Tensor bf16 = small.to(at::kBFloat16);
  at::Tensor f64 = small.to(at::kDouble);
  at::Tensor labels = at::arange(32 * 32, at::kLong).remainder(7).reshape({32, 32});
  at::Tensor i32 = labels.to(at::kInt);
  at::Tensor mask = (at::arange(32, at::kLong).reshape({32, 1}) + at::arange(32, at::kLong).reshape({1, 32})).remainder(2).to(at::kBool);
  at::Tensor vec = at::arange(100, at::kFloat);
  at::Tensor scalar = at::scalar_tensor(3.5, at::kFloat);
  at::Tensor big5 = at::arange(2 * 3 * 4 * 5 * 6, at::kFloat).reshape({2, 3, 4, 5, 6});
  at::Tensor expanded = at::arange(32, at::kFloat).reshape({1, 32}).expand({16, 32}); // stride 0
  // A CNN-like stack of 64 feature maps (32x32), each a different stripe pattern.
  at::Tensor cidx = at::arange(64, at::kFloat).reshape({64, 1, 1});
  at::Tensor ys = at::arange(32, at::kFloat).reshape({1, 32, 1});
  at::Tensor xs = at::arange(32, at::kFloat).reshape({1, 1, 32});
  at::Tensor feat = at::sin(xs * (cidx.remainder(8) + 1) * 0.2) * at::cos(ys * (cidx.div(8, "floor") + 1) * 0.2);
  at::Tensor undef;
  std::vector<at::Tensor> list{chw, sliced};
  at::Tensor* ptr = &chw;

  double s = consume(chw);
  std::printf("%f %d %p %zu\n", s, int(undef.defined()), (void*)ptr, list.size()); // BREAK
  return 0;
}
