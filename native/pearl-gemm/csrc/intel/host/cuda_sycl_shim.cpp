#include "sycl_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

namespace akoya::intel {
namespace {

std::once_flag g_init_once;
std::unique_ptr<sycl::queue> g_default_queue;

void init_default_queue() {
  g_default_queue = std::make_unique<sycl::queue>(
      sycl::gpu_selector_v,
      sycl::property_list{sycl::property::queue::in_order{},
                          sycl::property::queue::enable_profiling{}});
}

}  // namespace

sycl::queue& default_queue() {
  std::call_once(g_init_once, init_default_queue);
  return *g_default_queue;
}

sycl::queue* as_queue(void* stream) {
  return stream ? static_cast<sycl::queue*>(stream) : &default_queue();
}

}  // namespace akoya::intel

namespace {

struct CuEvent {
  sycl::event ev;
};

int ok_or_error(auto&& fn) {
  try {
    fn();
    return 0;
  } catch (...) {
    return 999;
  }
}

}  // namespace

extern "C" {

int cuInit(unsigned int) {
  return ok_or_error([] { (void)akoya::intel::default_queue(); });
}

int cuDriverGetVersion(int* v) {
  if (v) *v = 12000;
  return 0;
}

int cuDeviceGetCount(int* c) {
  return ok_or_error([&] {
    (void)akoya::intel::default_queue();
    if (c) *c = 1;
  });
}

int cuDeviceGet(int* dev, int ordinal) {
  if (!dev || ordinal != 0) return 1;
  *dev = 0;
  return 0;
}

int cuDeviceGetName(char* name, int len, int) {
  return ok_or_error([&] {
    auto s = akoya::intel::default_queue().get_device().get_info<sycl::info::device::name>();
    if (name && len > 0) {
      std::strncpy(name, s.c_str(), static_cast<size_t>(len));
      name[len - 1] = '\0';
    }
  });
}

int cuDeviceTotalMem_v2(size_t* b, int) {
  return ok_or_error([&] {
    auto bytes = akoya::intel::default_queue()
                     .get_device()
                     .get_info<sycl::info::device::global_mem_size>();
    if (b) *b = static_cast<size_t>(bytes);
  });
}

int cuDeviceGetPCIBusId(char* s, int len, int) {
  const char* id = "0000:03:00.0";
  if (s && len > 0) {
    std::strncpy(s, id, static_cast<size_t>(len));
    s[len - 1] = '\0';
  }
  return 0;
}

int cuDeviceComputeCapability(int* major, int* minor, int) {
  if (major) *major = 20;
  if (minor) *minor = 1;
  return 0;
}

int cuDeviceGetAttribute(int* pi, int attr, int) {
  if (!pi) return 1;
  auto dev = akoya::intel::default_queue().get_device();
  switch (attr) {
    case 16:
      *pi = dev.has(sycl::aspect::ext_intel_gpu_eu_count)
                ? dev.get_info<sycl::ext::intel::info::device::gpu_eu_count>()
                : 0;
      break;
    case 13:
      *pi = static_cast<int>(dev.get_info<sycl::info::device::max_clock_frequency>() * 1000);
      break;
    case 36:
      *pi = dev.has(sycl::aspect::ext_intel_memory_clock_rate)
                ? static_cast<int>(dev.get_info<sycl::ext::intel::info::device::memory_clock_rate>())
                : 0;
      break;
    case 37:
      *pi = dev.has(sycl::aspect::ext_intel_memory_bus_width)
                ? static_cast<int>(dev.get_info<sycl::ext::intel::info::device::memory_bus_width>())
                : 0;
      break;
    default:
      *pi = 0;
      break;
  }
  return 0;
}

int cuCtxCreate_v2(void** ctx, unsigned int, int) {
  if (ctx) *ctx = &akoya::intel::default_queue();
  return 0;
}

int cuCtxDestroy_v2(void*) { return 0; }
int cuCtxSetCurrent(void*) { return 0; }
int cuDevicePrimaryCtxRetain(void** ctx, int) {
  if (ctx) *ctx = &akoya::intel::default_queue();
  return 0;
}
int cuDevicePrimaryCtxRelease_v2(int) { return 0; }
int cuDevicePrimaryCtxSetFlags_v2(int, unsigned int) { return 0; }

int cuMemAlloc_v2(void** dptr, size_t n) {
  return ok_or_error([&] { *dptr = sycl::malloc_device<uint8_t>(n, akoya::intel::default_queue()); });
}

int cuMemFree_v2(void* dptr) {
  return ok_or_error([&] {
    if (dptr) sycl::free(dptr, akoya::intel::default_queue());
  });
}

int cuMemGetInfo_v2(size_t* fr, size_t* tot) {
  return ok_or_error([&] {
    size_t total = static_cast<size_t>(
        akoya::intel::default_queue().get_device().get_info<sycl::info::device::global_mem_size>());
    if (tot) *tot = total;
    if (fr) *fr = total / 2;
  });
}

int cuMemHostAlloc(void** pp, size_t n, unsigned int) {
  return ok_or_error([&] { *pp = sycl::malloc_host<uint8_t>(n, akoya::intel::default_queue()); });
}

int cuMemFreeHost(void* p) {
  return ok_or_error([&] {
    if (p) sycl::free(p, akoya::intel::default_queue());
  });
}

int cuMemcpyHtoD_v2(void* dst, const void* src, size_t n) {
  return ok_or_error([&] { akoya::intel::default_queue().memcpy(dst, src, n).wait(); });
}

int cuMemcpyDtoH_v2(void* dst, const void* src, size_t n) {
  return ok_or_error([&] { akoya::intel::default_queue().memcpy(dst, src, n).wait(); });
}

int cuMemcpyHtoDAsync_v2(void* dst, const void* src, size_t n, void* s) {
  return ok_or_error([&] { akoya::intel::as_queue(s)->memcpy(dst, src, n); });
}

int cuMemcpyDtoHAsync_v2(void* dst, const void* src, size_t n, void* s) {
  return ok_or_error([&] { akoya::intel::as_queue(s)->memcpy(dst, src, n); });
}

int cuMemsetD8_v2(void* dst, unsigned char v, size_t n) {
  return ok_or_error([&] { akoya::intel::default_queue().memset(dst, v, n).wait(); });
}

int cuMemsetD8Async(void* dst, unsigned char v, size_t n, void* s) {
  return ok_or_error([&] { akoya::intel::as_queue(s)->memset(dst, v, n); });
}

int cuStreamCreate(void** s, unsigned int) {
  return ok_or_error([&] {
    auto& q = akoya::intel::default_queue();
    *s = new sycl::queue(q.get_context(), q.get_device(),
                         sycl::property_list{sycl::property::queue::in_order{},
                                             sycl::property::queue::enable_profiling{}});
  });
}

int cuStreamSynchronize(void* s) {
  return ok_or_error([&] { akoya::intel::as_queue(s)->wait_and_throw(); });
}

int cuStreamDestroy_v2(void* s) {
  return ok_or_error([&] {
    if (s) {
      auto* q = static_cast<sycl::queue*>(s);
      q->wait_and_throw();
      delete q;
    }
  });
}

int cuEventCreate(void** e, unsigned int) {
  if (!e) return 1;
  *e = new CuEvent{};
  return 0;
}

int cuEventRecord(void* e, void* s) {
  if (!e) return 1;
  return ok_or_error([&] {
    auto* ev = static_cast<CuEvent*>(e);
    ev->ev = akoya::intel::as_queue(s)->submit([](sycl::handler& h) {
      h.single_task<class akoya_intel_event_marker>([] {});
    });
  });
}

int cuEventSynchronize(void* e) {
  if (!e) return 1;
  return ok_or_error([&] { static_cast<CuEvent*>(e)->ev.wait_and_throw(); });
}

int cuEventElapsedTime(float* ms, void* a, void* b) {
  if (!ms || !a || !b) return 1;
  return ok_or_error([&] {
    auto& ea = static_cast<CuEvent*>(a)->ev;
    auto& eb = static_cast<CuEvent*>(b)->ev;
    eb.wait_and_throw();
    try {
      auto start = ea.get_profiling_info<sycl::info::event_profiling::command_start>();
      auto end = eb.get_profiling_info<sycl::info::event_profiling::command_end>();
      *ms = static_cast<float>(static_cast<double>(end - start) / 1.0e6);
    } catch (...) {
      *ms = 0.0f;
    }
  });
}

int cuEventDestroy_v2(void* e) {
  delete static_cast<CuEvent*>(e);
  return 0;
}

}  // extern "C"
