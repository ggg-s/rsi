/* fake_metadef.cpp — batch3 假 libmetadef.so。
 *
 * 按真实 CANN `graph/ascend_string.h`（ascend_string.h 已抓回本地 reference，
 * 见 include/ref_headers/）的**精确 shape** 实现 ge::AscendString：
 *   - 存储 = std::shared_ptr<std::string> name_（与原头一字不差）
 *   - 方法 = GetString()/GetLength()/Find()/Hash() + 全套比较符
 *   - **没有** c_str()/empty()/size()（那些是旧假头的错误 shape）
 * 编译用真实 toolkit 头（-I /usr/local/Ascend/.../include），产物经
 * LD_LIBRARY_PATH 前置遮蔽真实 libmetadef.so —— 进程内仅 fake 实现，与
 * mooncake engine.so 中 inline 使用的 AscendString 布局自洽。
 */
#include "graph/ascend_string.h"

#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <string>

namespace ge {

AscendString::AscendString(const char_t *const name) : name_() {
  if (name) {
    name_ = std::make_shared<std::string>(name);
  }
}

AscendString::AscendString(const char_t *const name, size_t length) : name_() {
  if (name) {
    name_ = std::make_shared<std::string>(name, length);
  }
}

const char_t *AscendString::GetString() const {
  return name_ ? name_->c_str() : "";
}

size_t AscendString::GetLength() const {
  return name_ ? name_->size() : 0;
}

size_t AscendString::Find(const AscendString &other) const {
  if (!name_ || !other.name_) {
    return std::string::npos;
  }
  return name_->find(*other.name_);
}

size_t AscendString::Hash() const {
  return name_ ? std::hash<std::string>{}(*name_) : 0;
}

bool AscendString::operator<(const AscendString &d) const {
  return std::strcmp(GetString(), d.GetString()) < 0;
}

bool AscendString::operator>(const AscendString &d) const {
  return std::strcmp(GetString(), d.GetString()) > 0;
}

bool AscendString::operator<=(const AscendString &d) const {
  return std::strcmp(GetString(), d.GetString()) <= 0;
}

bool AscendString::operator>=(const AscendString &d) const {
  return std::strcmp(GetString(), d.GetString()) >= 0;
}

bool AscendString::operator==(const AscendString &d) const {
  return std::strcmp(GetString(), d.GetString()) == 0;
}

bool AscendString::operator!=(const AscendString &d) const {
  return std::strcmp(GetString(), d.GetString()) != 0;
}

bool AscendString::operator==(const char_t *const d) const {
  if (d == nullptr) {
    return name_ == nullptr;
  }
  return name_ && std::strcmp(name_->c_str(), d) == 0;
}

bool AscendString::operator!=(const char_t *const d) const {
  return !(*this == d);
}

}  // namespace ge
