// File-backed construction scratch for LightGBM 4.6.0 on Windows.
// USAGE: build_native.py installs this header; set NUMERENG_LGBM_SCRATCH_DIR.
// Only the temporary odd-row buffer changes storage; Push and bin math stay intact.
#ifndef NUMERENG_MAPPED_SCRATCH_HPP_
#define NUMERENG_MAPPED_SCRATCH_HPP_

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// --------------------------------------------------------------------------- //
// Per-feature scratch lifetime (not copied by DenseBin::Clone)
// --------------------------------------------------------------------------- //
namespace LightGBM {
class NumerengScratch {
 public:
  NumerengScratch() = default;
  NumerengScratch(const NumerengScratch&) = delete;
  NumerengScratch& operator=(const NumerengScratch&) = delete;
  ~NumerengScratch() { clear(); }

  bool empty() const { return size_ == 0; }
  uint8_t& operator[](size_t index) { return data_[index]; }

  void resize(size_t size, uint8_t value) {
    if (!empty() || value != 0) {
      throw std::runtime_error("Unexpected LightGBM scratch resize");
    }
    if (size == 0) return;
#ifdef _WIN32
    wchar_t directory[MAX_PATH];
    DWORD length = GetEnvironmentVariableW(L"NUMERENG_LGBM_SCRATCH_DIR", directory, MAX_PATH);
    if (length != 0) {
      if (length >= MAX_PATH) throw std::runtime_error("Scratch path too long");
      wchar_t name[MAX_PATH];
      if (!GetTempFileNameW(directory, L"lgb", 0, name)) fail("GetTempFileName");
      file_ = CreateFileW(name, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
      if (file_ == INVALID_HANDLE_VALUE) {
        DWORD error = GetLastError();
        DeleteFileW(name);
        SetLastError(error);
        fail("CreateFile");
      }
      LARGE_INTEGER bytes;
      bytes.QuadPart = static_cast<LONGLONG>(size);
      if (!SetFilePointerEx(file_, bytes, nullptr, FILE_BEGIN) || !SetEndOfFile(file_)) {
        fail("SetEndOfFile");
      }
      mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READWRITE, 0, 0, nullptr);
      if (!mapping_) fail("CreateFileMapping");
      data_ = static_cast<uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_ALL_ACCESS, 0, 0, size));
      if (!data_) fail("MapViewOfFile");
      // SetEndOfFile does not promise initialized bytes; match vector(size, 0) exactly.
      std::memset(data_, 0, size);
      size_ = size;
      return;
    }
#endif
    memory_.resize(size, 0);
    data_ = memory_.data();
    size_ = size;
  }

  void clear() noexcept {
#ifdef _WIN32
    if (mapping_) {
      if (data_) UnmapViewOfFile(data_);
      CloseHandle(mapping_);
      mapping_ = nullptr;
    }
    if (file_ != INVALID_HANDLE_VALUE) {
      CloseHandle(file_);  // Delete-on-close also cleans up after worker termination.
      file_ = INVALID_HANDLE_VALUE;
    }
#endif
    std::vector<uint8_t>().swap(memory_);
    data_ = nullptr;
    size_ = 0;
  }

 private:
  std::vector<uint8_t> memory_;
  uint8_t* data_ = nullptr;
  size_t size_ = 0;
#ifdef _WIN32
  HANDLE file_ = INVALID_HANDLE_VALUE;
  HANDLE mapping_ = nullptr;
  void fail(const char* operation) {
    DWORD error = GetLastError();
    clear();
    throw std::runtime_error(std::string("LightGBM mapped scratch ") + operation +
                             " failed: " + std::to_string(error));
  }
#endif
};
}  // namespace LightGBM
#endif
