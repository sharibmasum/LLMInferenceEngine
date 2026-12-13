#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace llm {

class JsonValue {
 public:
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue>;

  JsonValue() : data_(nullptr) {}
  explicit JsonValue(std::nullptr_t) : data_(nullptr) {}
  explicit JsonValue(bool b) : data_(b) {}
  explicit JsonValue(std::int64_t i) : data_(i) {}
  explicit JsonValue(double d) : data_(d) {}
  explicit JsonValue(std::string s) : data_(std::move(s)) {}
  explicit JsonValue(Array a) : data_(std::move(a)) {}
  explicit JsonValue(Object o) : data_(std::move(o)) {}

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
  bool is_bool() const { return std::holds_alternative<bool>(data_); }
  bool is_int() const { return std::holds_alternative<std::int64_t>(data_); }
  bool is_double() const { return std::holds_alternative<double>(data_); }
  bool is_number() const { return is_int() || is_double(); }
  bool is_string() const { return std::holds_alternative<std::string>(data_); }
  bool is_array() const { return std::holds_alternative<Array>(data_); }
  bool is_object() const { return std::holds_alternative<Object>(data_); }

  bool as_bool() const {
    if (!is_bool()) {
      throw std::runtime_error("JSON value is not a boolean");
    }
    return std::get<bool>(data_);
  }

  std::int64_t as_int() const {
    if (!is_int()) {
      throw std::runtime_error("JSON value is not an integer");
    }
    return std::get<std::int64_t>(data_);
  }

  double as_double() const {
    if (is_double()) {
      return std::get<double>(data_);
    }
    if (is_int()) {
      return static_cast<double>(std::get<std::int64_t>(data_));
    }
    throw std::runtime_error("JSON value is not a number");
  }

  const std::string& as_string() const {
    if (!is_string()) {
      throw std::runtime_error("JSON value is not a string");
    }
    return std::get<std::string>(data_);
  }

  const Array& as_array() const {
    if (!is_array()) {
      throw std::runtime_error("JSON value is not an array");
    }
    return std::get<Array>(data_);
  }

  const Object& as_object() const {
    if (!is_object()) {
      throw std::runtime_error("JSON value is not an object");
    }
    return std::get<Object>(data_);
  }

  bool contains(const std::string& key) const {
    if (!is_object()) {
      return false;
    }
    const auto& obj = std::get<Object>(data_);
    return obj.find(key) != obj.end();
  }

  const JsonValue& at(const std::string& key) const {
    const auto& obj = as_object();
    auto it = obj.find(key);
    if (it == obj.end()) {
      throw std::runtime_error("Missing required JSON key: " + key);
    }
    return it->second;
  }

 private:
  std::variant<std::nullptr_t, bool, std::int64_t, double, std::string, Array, Object>
      data_;
};

// Parse a complete RFC 8259 JSON document from text.
JsonValue parse_json(std::string_view text);

}  // namespace llm
