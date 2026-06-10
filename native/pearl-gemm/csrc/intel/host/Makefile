ifeq ($(origin CXX),default)
CXX := icpx
endif
CXXFLAGS ?= -O3 -std=c++20 -fsycl
ONEAPI_DEVICE_SELECTOR ?= level_zero:gpu

.PHONY: all clean

all: libcuda.so.1 libpearl_gemm_capi.so

libcuda.so.1: cuda_sycl_shim.cpp sycl_runtime.hpp
	$(CXX) $(CXXFLAGS) -fPIC -shared cuda_sycl_shim.cpp -o $@

libpearl_gemm_capi.so: pearl_gemm_capi_intel.cpp cuda_sycl_shim.cpp blake3_sycl.hpp sycl_runtime.hpp ../../capi/pearl_gemm_capi.h
	$(CXX) $(CXXFLAGS) -fPIC -shared pearl_gemm_capi_intel.cpp cuda_sycl_shim.cpp -o $@

clean:
	rm -f libcuda.so.1 libpearl_gemm_capi.so
