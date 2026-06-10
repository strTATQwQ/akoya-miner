#pragma once

#include <sycl/sycl.hpp>

namespace akoya::intel {

sycl::queue& default_queue();
sycl::queue* as_queue(void* stream);

}  // namespace akoya::intel
