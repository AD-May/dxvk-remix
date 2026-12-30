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
#pragma once

#include <array>
#include <atomic>
#include <string>
#include <vector>

#include "rtx_common_object.h"
#include "../dxvk_buffer.h"

namespace dxvk {

  /**
   * \brief Remembers which resource used which GPU addresses
   *
   * Filled by the driver through VK_EXT_device_address_binding_report. It tells for the address of a GPU fault whether
   * it belongs to a resource, to one that was destroyed, or to nothing.
   */
  class RtxGpuAddressTracker {
  public:
    static void enable(const Rc<vk::InstanceFn>& vki);
    static void setFrame(uint64_t frameId);
    static void describe(uint64_t address, uint64_t precision);
  };

  /**
   * \brief Records how far the GPU got, for the log of a device loss
   *
   * Every marker is written twice into host memory with VK_AMD_buffer_marker: once when the command processor
   * reaches it and once when all work before it has finished. After a hang the memory still holds the last values,
   * so everything between the two is the work that did not finish.
   */
  class RtxGpuBreadcrumbs : public CommonDeviceObject {
  public:
    // Command buffers that can run at the same time need their own stream.
    enum Stream : uint32_t {
      Render,
      FrameGeneration,
      StreamCount
    };

    enum Flags : uint32_t {
      None = 0,
      HistoryReset = 1u << 0,
      CameraCut = 1u << 1,
      AsyncQueue = 1u << 2,
    };

    explicit RtxGpuBreadcrumbs(DxvkDevice* device);
    ~RtxGpuBreadcrumbs();

    void onDestroy() override;

    // Marks the end of the work called label. The label has to be a string literal. Only one thread at a time can
    // record into a stream.
    void mark(VkCommandBuffer cmdBuffer, Stream stream, const char* label, uint64_t frameId, uint32_t flags = None);

    // Called by the thread that records the frames. Creates the buffer in the first frame and logs the video memory in
    // use from time to time.
    void onFrame(uint64_t frameId);

    void dump(const char* reason) const;

    // Remembers the address of a destroyed acceleration structure, to recognize it in the address of a GPU fault.
    void noteFreedRange(uint64_t address, uint64_t size, uint32_t frameLastTouched);

    // The breadcrumbs of the device, for callbacks that have no device. Null before creation and after destruction.
    static RtxGpuBreadcrumbs* get() {
      return s_instance.load(std::memory_order_acquire);
    }

  private:
    static constexpr uint32_t kEntryCount = 1024;
    static constexpr uint32_t kMemoryLogInterval = 2400;
    static constexpr uint32_t kFreedRangeCount = 8192;

    struct Entry {
      const char* label = nullptr;
      uint64_t frameId = 0;
      uint32_t flags = 0;
    };

    struct StreamState {
      std::array<Entry, kEntryCount> entries;
      std::atomic<uint32_t> recorded = { 0 };
    };

    struct FreedRange {
      uint64_t address = 0;
      uint64_t size = 0;
      uint32_t frameLastTouched = 0;
      uint32_t frameFreed = 0;
    };

    void initialize();
    void dumpFault() const;
    std::string getMemoryUsage() const;

    static std::atomic<RtxGpuBreadcrumbs*> s_instance;

    Rc<DxvkBuffer> m_buffer;
    std::array<StreamState, StreamCount> m_streams;
    uint32_t m_frameCounter = 0;
    bool m_initialized = false;

    mutable dxvk::mutex m_freedMutex;
    std::vector<FreedRange> m_freedRanges;
    uint32_t m_freedNext = 0;
  };

} // namespace dxvk
