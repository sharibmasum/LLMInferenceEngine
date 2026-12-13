#include "core/json.hpp"

#include <cctype>
#include <cstdlib>
#include <limits>
#include <sstream>

namespace llm {

namespace {

constexpr int kMaxJsonDepth = 128;

class JsonParser {
 public:
  explicit JsonParser(std::string_view input) : input_(input), pos_(0) {}

  JsonValue parse() {
    skip_ws();
    JsonValue val = parse_value(0);
    skip_ws();
    if (pos_ != input_.size()) {
      fail("Unexpected trailing characters after JSON value");
    }
    return val;
  }

 private:
  [[noreturn]] void fail(const std::string& msg) const {
    std::ostringstream oss;
    oss << "JSON parse error at offset " << pos_ << ": " << msg;
    throw std::runtime_error(oss.str());
  }

  void skip_ws() {
    while (pos_ < input_.size()) {
      const char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= input_.size()) {
      fail("Unexpected end of input");
    }
    return input_[pos_];
  }

  char get() {
    char c = peek();
    ++pos_;
    return c;
  }

  void expect(char expected) {
    char actual = get();
    if (actual != expected) {
      fail(std::string("Expected '") + expected + "'");
    }
  }

  JsonValue parse_value(int depth) {
    if (depth > kMaxJsonDepth) {
      fail("Maximum JSON nesting depth exceeded");
    }
    skip_ws();
    char c = peek();
    switch (c) {
      case 'n':
        return parse_null();
      case 't':
      case 'f':
        return parse_bool();
      case '"':
        return JsonValue(parse_string());
      case '[':
        return parse_array(depth + 1);
      case '{':
        return parse_object(depth + 1);
      default:
        if (c == '-' || (c >= '0' && c <= '9')) {
          return parse_number();
        }
        fail("Unexpected character while parsing JSON value");
    }
  }

  JsonValue parse_null() {
    if (input_.substr(pos_, 4) != "null") {
      fail("Invalid literal (expected null)");
    }
    pos_ += 4;
    return JsonValue(nullptr);
  }

  JsonValue parse_bool() {
    if (input_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return JsonValue(true);
    }
    if (input_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return JsonValue(false);
    }
    fail("Invalid boolean literal");
  }

  static void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
      out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      throw std::runtime_error("Invalid Unicode code point in JSON string");
    }
  }

  std::uint16_t parse_hex4() {
    if (pos_ + 4 > input_.size()) {
      fail("Truncated \\uXXXX escape sequence");
    }
    std::uint16_t val = 0;
    for (int i = 0; i < 4; ++i) {
      char c = input_[pos_++];
      val = static_cast<std::uint16_t>(val << 4);
      if (c >= '0' && c <= '9') {
        val |= static_cast<std::uint16_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        val |= static_cast<std::uint16_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        val |= static_cast<std::uint16_t>(10 + (c - 'A'));
      } else {
        fail("Invalid hex digit in \\uXXXX escape");
      }
    }
    return val;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos_ < input_.size()) {
      char c = get();
      if (c == '"') {
        return out;
      }
      if (static_cast<unsigned char>(c) < 0x20) {
        fail("Unescaped control character in JSON string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      char esc = get();
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          std::uint16_t code = parse_hex4();
          if (code >= 0xD800 && code <= 0xDBFF) {
            if (pos_ + 2 > input_.size() || input_[pos_] != '\\' ||
                input_[pos_ + 1] != 'u') {
              fail("Missing low surrogate in JSON \\u escape");
            }
            pos_ += 2;
            std::uint16_t low = parse_hex4();
            if (low < 0xDC00 || low > 0xDFFF) {
              fail("Invalid low surrogate in JSON \\u escape");
            }
            std::uint32_t cp =
                0x10000u + ((static_cast<std::uint32_t>(code - 0xD800) << 10) |
                            static_cast<std::uint32_t>(low - 0xDC00));
            append_utf8(out, cp);
          } else {
            append_utf8(out, code);
          }
          break;
        }
        default:
          fail("Invalid escape sequence in JSON string");
      }
    }
    fail("Unterminated JSON string");
  }

  JsonValue parse_number() {
    const std::size_t start = pos_;
    bool is_float = false;

    if (input_[pos_] == '-') {
      ++pos_;
    }
    if (pos_ >= input_.size()) {
      fail("Invalid number: expected digit");
    }
    if (input_[pos_] == '0') {
      ++pos_;
    } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
      while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      fail("Invalid number format");
    }

    if (pos_ < input_.size() && input_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        fail("Invalid fraction in JSON number");
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    }

    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
        ++pos_;
      }
      if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        fail("Invalid exponent in JSON number");
      }
      while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    }

    std::string token(input_.substr(start, pos_ - start));
    if (!is_float) {
      char* end = nullptr;
      errno = 0;
      long long val = std::strtoll(token.c_str(), &end, 10);
      if (errno == 0 && end == token.c_str() + token.size()) {
        return JsonValue(static_cast<std::int64_t>(val));
      }
    }

    char* end = nullptr;
    errno = 0;
    double dval = std::strtod(token.c_str(), &end);
    if (errno != 0 || end != token.c_str() + token.size()) {
      fail("Number out of range: " + token);
    }
    return JsonValue(dval);
  }

  JsonValue parse_array(int depth) {
    expect('[');
    JsonValue::Array arr;
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      return JsonValue(std::move(arr));
    }
    while (true) {
      arr.push_back(parse_value(depth));
      skip_ws();
      char c = get();
      if (c == ']') {
        break;
      }
      if (c != ',') {
        fail("Expected ',' or ']' in JSON array");
      }
    }
    return JsonValue(std::move(arr));
  }

  JsonValue parse_object(int depth) {
    expect('{');
    JsonValue::Object obj;
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return JsonValue(std::move(obj));
    }
    while (true) {
      skip_ws();
      if (peek() != '"') {
        fail("Expected string key in JSON object");
      }
      std::string key = parse_string();
      skip_ws();
      expect(':');
      JsonValue val = parse_value(depth);
      obj.insert_or_assign(std::move(key), std::move(val));
      skip_ws();
      char c = get();
      if (c == '}') {
        break;
      }
      if (c != ',') {
        fail("Expected ',' or '}' in JSON object");
      }
    }
    return JsonValue(std::move(obj));
  }

  std::string_view input_;
  std::size_t pos_;
};

}  // namespace

JsonValue parse_json(std::string_view text) {
  JsonParser parser(text);
  return parser.parse();
}

}  // namespace llm
