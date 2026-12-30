/*
* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#include "rtx_fork_gpu_breadcrumbs.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "../dxvk_adapter.h"
#include "../dxvk_device.h"

namespace dxvk {

  std::atomic<RtxGpuBreadcrumbs*> RtxGpuBreadcrumbs::s_instance = { nullptr };

  namespace {
    constexpr VkDeviceSize kStreamStride = 2 * sizeof(uint32_t);

    std::string describeFlags(uint32_t flags) {
      std::string result;
      if (flags & RtxGpuBreadcrumbs::HistoryReset) {
        result += " historyReset";
      }
      if (flags & RtxGpuBreadcrumbs::CameraCut) {
        result += " cameraCut";
      }
      if (flags & RtxGpuBreadcrumbs::AsyncQueue) {
        result += " asyncQueue";
      }
      return result;
    }
  }

  RtxGpuBreadcrumbs::RtxGpuBreadcrumbs(DxvkDevice* device)
    : CommonDeviceObject(device) {
  }

  RtxGpuBreadcrumbs::~RtxGpuBreadcrumbs() {
    onDestroy();
  }

  void RtxGpuBreadcrumbs::onDestroy() {
    RtxGpuBreadcrumbs* self = this;
    s_instance.compare_exchange_strong(self, nullptr);
  }

  void RtxGpuBreadcrumbs::initialize() {
#ifdef VK_AMD_buffer_marker
    DxvkDevice* device = m_device;
    if (device->extensions().amdBufferMarker && device->vkd()->vkCmdWriteBufferMarkerAMD != nullptr) {
      DxvkBufferCreateInfo info = {};
      info.size = StreamCount * kStreamStride;
      info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access = VK_ACCESS_TRANSFER_WRITE_BIT;

      m_buffer = device->createBuffer(info,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        DxvkMemoryStats::Category::RTXBuffer, "GPU breadcrumbs");

      if (m_buffer->mapPtr(0) != nullptr) {
        std::memset(m_buffer->mapPtr(0), 0, info.size);
      } else {
        m_buffer = nullptr;
      }
    }
#endif

    Logger::info(str::format("[Breadcrumbs] ", m_buffer != nullptr ? "enabled" : "not available",
      m_device->extensions().extDeviceFault ? ", fault addresses enabled" : ", fault addresses not available"));
    s_instance.store(this, std::memory_order_release);
  }

  void RtxGpuBreadcrumbs::mark(VkCommandBuffer cmdBuffer, Stream stream, const char* label, uint64_t frameId, uint32_t flags) {
#ifdef VK_AMD_buffer_marker
    // The instance is published once the buffer exists.
    if (get() != this || m_buffer == nullptr || cmdBuffer == VK_NULL_HANDLE) {
      return;
    }

    StreamState& state = m_streams[stream];
    // Zero is the value of a stream without any finished work.
    const uint32_t id = state.recorded.load(std::memory_order_relaxed) + 1;
    Entry& entry = state.entries[id % kEntryCount];
    entry.label = label;
    entry.frameId = frameId;
    entry.flags = flags;
    state.recorded.store(id, std::memory_order_release);

    const DxvkBufferSliceHandle slice = m_buffer->getSliceHandle();
    const VkDeviceSize offset = slice.offset + stream * kStreamStride;
    const auto& vkd = m_device->vkd();
    vkd->vkCmdWriteBufferMarkerAMD(cmdBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slice.handle, offset, id);
    vkd->vkCmdWriteBufferMarkerAMD(cmdBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slice.handle, offset + sizeof(uint32_t), id);
#endif
  }

  void RtxGpuBreadcrumbs::onFrame(uint64_t frameId) {
    RtxGpuAddressTracker::setFrame(frameId);

    if (!m_initialized) {
      m_initialized = true;
      initialize();
    }

    if (m_frameCounter++ % kMemoryLogInterval == 0) {
      Logger::info(str::format("[Memory] frame=", frameId, getMemoryUsage()));
    }
  }

  std::string RtxGpuBreadcrumbs::getMemoryUsage() const {
    const DxvkAdapterMemoryInfo memory = m_device->adapter()->getMemoryHeapInfo();
    std::string result;
    for (uint32_t i = 0; i < memory.heapCount; i++) {
      const bool isVram = memory.heaps[i].heapFlags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
      result += str::format(isVram ? " vram=" : " shared=", memory.heaps[i].memoryAllocated >> 20, "/", memory.heaps[i].memoryBudget >> 20, "MB");
    }
    return result;
  }

  namespace {
    struct AddressRange {
      uint64_t address = 0;
      uint64_t size = 0;
      uint64_t handle = 0;
      uint32_t objectType = 0;
      uint32_t flags = 0;
      uint64_t frameBound = 0;
      uint64_t frameUnbound = 0;
      std::string name;
    };

    struct AddressTrackerState {
      std::mutex mutex;
      std::map<uint64_t, AddressRange> live;
      std::deque<AddressRange> unbound;
      std::atomic<uint64_t> frame = { 0 };
      VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    };

    constexpr size_t kMaxUnboundRanges = 131072;

    // Never destroyed, because the driver can report until the process ends.
    AddressTrackerState& addressTracker() {
      static AddressTrackerState* s_state = new AddressTrackerState();
      return *s_state;
    }

    std::string describeRange(const AddressRange& range) {
      return str::format("object type ", range.objectType, " handle=0x", std::hex, range.handle, " address=0x", range.address,
        " size=0x", range.size, " flags=0x", range.flags, std::dec, " bound in frame ", range.frameBound,
        range.name.empty() ? "" : " name=", range.name);
    }

#ifdef VK_EXT_device_address_binding_report
    VKAPI_ATTR VkBool32 VKAPI_CALL onAddressBinding(
      VkDebugUtilsMessageSeverityFlagBitsEXT severity,
      VkDebugUtilsMessageTypeFlagsEXT types,
      const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
      void* pUserData) {
      const VkBaseInStructure* pNext = pCallbackData != nullptr ? static_cast<const VkBaseInStructure*>(pCallbackData->pNext) : nullptr;
      while (pNext != nullptr && pNext->sType != VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT) {
        pNext = pNext->pNext;
      }
      if (pNext == nullptr) {
        return VK_FALSE;
      }

      const auto& data = *reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(pNext);
      AddressTrackerState& state = *static_cast<AddressTrackerState*>(pUserData);
      const uint64_t frame = state.frame.load(std::memory_order_relaxed);

      std::lock_guard<std::mutex> lock(state.mutex);
      if (data.bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT) {
        AddressRange range;
        range.address = data.baseAddress;
        range.size = data.size;
        range.flags = data.flags;
        range.frameBound = frame;
        if (pCallbackData->objectCount > 0 && pCallbackData->pObjects != nullptr) {
          range.handle = pCallbackData->pObjects[0].objectHandle;
          range.objectType = uint32_t(pCallbackData->pObjects[0].objectType);
          if (pCallbackData->pObjects[0].pObjectName != nullptr) {
            range.name = pCallbackData->pObjects[0].pObjectName;
          }
        }
        state.live[data.baseAddress] = std::move(range);
      } else {
        auto entry = state.live.find(data.baseAddress);
        if (entry != state.live.end()) {
          entry->second.frameUnbound = frame;
          state.unbound.push_back(std::move(entry->second));
          state.live.erase(entry);
          if (state.unbound.size() > kMaxUnboundRanges) {
            state.unbound.pop_front();
          }
        }
      }
      return VK_FALSE;
    }
#endif
  }

  void RtxGpuAddressTracker::enable(const Rc<vk::InstanceFn>& vki) {
#ifdef VK_EXT_device_address_binding_report
    AddressTrackerState& state = addressTracker();
    if (state.messenger != VK_NULL_HANDLE || vki->vkCreateDebugUtilsMessengerEXT == nullptr) {
      return;
    }

    VkDebugUtilsMessengerCreateInfoEXT info = { VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
    info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
    info.pfnUserCallback = &onAddressBinding;
    info.pUserData = &state;
    const VkResult vr = vki->vkCreateDebugUtilsMessengerEXT(vki->instance(), &info, nullptr, &state.messenger);
    Logger::info(str::format("[Fault] address tracking ", vr == VK_SUCCESS ? "enabled" : "failed to start"));
#endif
  }

  void RtxGpuAddressTracker::setFrame(uint64_t frameId) {
    addressTracker().frame.store(frameId, std::memory_order_relaxed);
  }

  void RtxGpuAddressTracker::describe(uint64_t address, uint64_t precision) {
    AddressTrackerState& state = addressTracker();
    std::lock_guard<std::mutex> lock(state.mutex);

    if (state.live.empty()) {
      Logger::err("[Fault]     address tracking has no data");
      return;
    }

    const uint64_t last = address + precision - 1;
    Logger::err(str::format("[Fault]     tracked ranges: live=", state.live.size(), " unbound=", state.unbound.size()));

    // The first range that starts after the address, and the ones before it.
    const auto next = state.live.upper_bound(last);
    if (next != state.live.end()) {
      Logger::err(str::format("[Fault]     next live range, 0x", std::hex, next->first - address, std::dec, " bytes after: ", describeRange(next->second)));
    }
    if (next != state.live.begin()) {
      const AddressRange& range = std::prev(next)->second;
      if (range.address + range.size > address) {
        Logger::err(str::format("[Fault]     inside a live range: ", describeRange(range)));
      } else {
        Logger::err(str::format("[Fault]     previous live range, ended 0x", std::hex, address - (range.address + range.size), std::dec, " bytes before: ", describeRange(range)));
      }
    }

    uint32_t found = 0;
    for (auto range = state.unbound.rbegin(); range != state.unbound.rend() && found < 8; ++range) {
      if (range->address <= last && address < range->address + range->size) {
        Logger::err(str::format("[Fault]     was in a range that was unbound in frame ", range->frameUnbound, ": ", describeRange(*range)));
        found++;
      }
    }
    if (found == 0) {
      Logger::err("[Fault]     no resource that was destroyed recently used this address");
    }
  }

  void RtxGpuBreadcrumbs::noteFreedRange(uint64_t address, uint64_t size, uint32_t frameLastTouched) {
    std::lock_guard<dxvk::mutex> lock(m_freedMutex);

    if (m_freedRanges.size() < kFreedRangeCount) {
      m_freedRanges.emplace_back();
    }
    m_freedRanges[m_freedNext] = { address, size, frameLastTouched, uint32_t(m_device->getCurrentFrameId()) };
    m_freedNext = (m_freedNext + 1) % kFreedRangeCount;
  }

  void RtxGpuBreadcrumbs::dumpFault() const {
#ifdef VK_EXT_device_fault
    if (!m_device->extensions().extDeviceFault || m_device->vkd()->vkGetDeviceFaultInfoEXT == nullptr) {
      Logger::err("[Fault] VK_EXT_device_fault is not available");
      return;
    }

    VkDeviceFaultCountsEXT counts = { VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT };
    VkResult vr = m_device->vkd()->vkGetDeviceFaultInfoEXT(m_device->handle(), &counts, nullptr);
    if (vr != VK_SUCCESS) {
      Logger::err(str::format("[Fault] no information: ", vr));
      return;
    }

    std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendorInfos(counts.vendorInfoCount);
    VkDeviceFaultInfoEXT info = { VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT };
    info.pAddressInfos = addresses.data();
    info.pVendorInfos = vendorInfos.data();
    counts.vendorBinarySize = 0;
    vr = m_device->vkd()->vkGetDeviceFaultInfoEXT(m_device->handle(), &counts, &info);
    if (vr != VK_SUCCESS && vr != VK_INCOMPLETE) {
      Logger::err(str::format("[Fault] no information: ", vr));
      return;
    }

    Logger::err(str::format("[Fault] ", info.description, ", addresses=", counts.addressInfoCount, " vendorInfos=", counts.vendorInfoCount));
    for (uint32_t i = 0; i < counts.vendorInfoCount; i++) {
      Logger::err(str::format("[Fault]   ", vendorInfos[i].description, " code=0x", std::hex, vendorInfos[i].vendorFaultCode, " data=0x", vendorInfos[i].vendorFaultData));
    }

    std::lock_guard<dxvk::mutex> lock(m_freedMutex);
    for (uint32_t i = 0; i < counts.addressInfoCount; i++) {
      const VkDeviceFaultAddressInfoEXT& address = addresses[i];
      // 0 none, 1 invalid read, 2 invalid write, 3 invalid execute, 4 to 6 instruction pointers
      Logger::err(str::format("[Fault]   type=", uint32_t(address.addressType), " address=0x", std::hex, address.reportedAddress, " precision=0x", address.addressPrecision));

      const uint64_t precision = std::max<uint64_t>(address.addressPrecision, 1);
      const uint64_t first = address.reportedAddress & ~(precision - 1);
      const uint64_t last = first + precision - 1;
      RtxGpuAddressTracker::describe(first, precision);
      for (const FreedRange& range : m_freedRanges) {
        if (range.address <= last && first < range.address + range.size) {
          Logger::err(str::format("[Fault]     in a freed BLAS address=0x", std::hex, range.address, " size=0x", range.size, std::dec,
            " last used in frame ", range.frameLastTouched, ", freed in frame ", range.frameFreed));
        }
      }
    }
#endif
  }

  void RtxGpuBreadcrumbs::dump(const char* reason) const {
    Logger::err(str::format("[Breadcrumbs] GPU lost during ", reason, ", present frame=", m_device->getCurrentFrameId(), getMemoryUsage()));

    dumpFault();

    if (m_buffer == nullptr) {
      Logger::err("[Breadcrumbs] not available");
      return;
    }

    static constexpr std::array<const char*, StreamCount> kStreamNames = { "render", "frame generation" };
    const volatile uint32_t* values = reinterpret_cast<const volatile uint32_t*>(m_buffer->mapPtr(0));

    for (uint32_t i = 0; i < StreamCount; i++) {
      const StreamState& state = m_streams[i];
      const uint32_t reached = values[2 * i];
      const uint32_t finished = values[2 * i + 1];
      const uint32_t recorded = state.recorded.load(std::memory_order_acquire);

      Logger::err(str::format("[Breadcrumbs] ", kStreamNames[i], ": finished=", finished, " reached=", reached, " recorded=", recorded,
        finished == recorded ? " (all recorded work finished)" : ""));

      // The marker after the last one that was reached belongs to the work that the GPU was starting.
      const uint32_t first = finished > 4 ? finished - 4 : 1;
      const uint32_t last = std::min(std::max(reached, finished) + 6, recorded);
      for (uint32_t id = first; id <= last; id++) {
        if (recorded - id >= kEntryCount) {
          continue;
        }
        const Entry& entry = state.entries[id % kEntryCount];
        const char* status = id <= finished ? "finished   "
                           : id <= reached ? "UNFINISHED "
                           : id == std::max(reached, finished) + 1 ? "IN PROGRESS"
                           : "not started";
        Logger::err(str::format("[Breadcrumbs]   ", status, " ", id, " ", entry.label, " frame=", entry.frameId, describeFlags(entry.flags)));
      }
    }
  }

} // namespace dxvk
