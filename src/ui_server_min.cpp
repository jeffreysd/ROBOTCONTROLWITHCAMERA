#include "ui_server_min.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

namespace ui_min {

static inline uint64_t NowMs() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// ===== shared state/queue =====
static std::mutex g_state_mtx;
static State g_state;

static std::mutex g_cmd_mtx;
static std::deque<Command> g_cmdq;

static std::atomic<bool> g_running{false};
static std::string g_index_path;

// ===== small helpers =====
static std::string ReadFile(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return {};
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

static bool SendAll(int fd, const std::string& s) {
  const char* p = s.data();
  size_t left = s.size();
  while (left > 0) {
    ssize_t n = ::send(fd, p, left, 0);
    if (n <= 0) return false;
    p += n;
    left -= (size_t)n;
  }
  return true;
}

static std::string HttpResp(int code, const std::string& content_type, const std::string& body) {
  std::ostringstream o;
  o << "HTTP/1.1 " << code << " OK\r\n";
  o << "Connection: close\r\n";
  o << "Access-Control-Allow-Origin: *\r\n";
  o << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
  o << "Access-Control-Allow-Headers: Content-Type\r\n";
  o << "Content-Type: " << content_type << "\r\n";
  o << "Content-Length: " << body.size() << "\r\n";
  o << "\r\n";
  o << body;
  return o.str();
}

// very small JSON-ish extractor: good enough for our fixed payloads
static bool ExtractStringField(const std::string& body, const std::string& key, std::string& out) {
  // match: "key" : "value"
  const std::string pat = "\"" + key + "\"";
  size_t p = body.find(pat);
  if (p == std::string::npos) return false;
  p = body.find(':', p);
  if (p == std::string::npos) return false;
  p = body.find('"', p);
  if (p == std::string::npos) return false;
  size_t q = body.find('"', p + 1);
  if (q == std::string::npos) return false;
  out = body.substr(p + 1, q - (p + 1));
  return true;
}

static bool ExtractArray6(const std::string& body, const std::string& key, std::array<double,6>& out) {
  const std::string pat = "\"" + key + "\"";
  size_t p = body.find(pat);
  if (p == std::string::npos) return false;
  p = body.find('[', p);
  if (p == std::string::npos) return false;
  size_t q = body.find(']', p);
  if (q == std::string::npos) return false;
  std::string inside = body.substr(p + 1, q - (p + 1)); // without '[' ']'

  // parse 6 doubles separated by comma/space
  std::array<double,6> tmp{};
  int idx = 0;
  const char* s = inside.c_str();
  char* endp = nullptr;
  while (*s && idx < 6) {
    // skip non-number chars
    while (*s && !((*s >= '0' && *s <= '9') || *s=='-' || *s=='+' || *s=='.')) s++;
    if (!*s) break;
    double v = std::strtod(s, &endp);
    if (endp == s) break;
    tmp[idx++] = v;
    s = endp;
  }
  if (idx != 6) return false;
  out = tmp;
  return true;
}

static void PushCmd(const Command& c) {
  std::lock_guard<std::mutex> lk(g_cmd_mtx);
  if (g_cmdq.size() > 64) g_cmdq.pop_front();
  g_cmdq.push_back(c);
}

bool TryPopCommand(Command& out) {
  std::unique_lock<std::mutex> lk(g_cmd_mtx, std::try_to_lock);
  if (!lk.owns_lock()) return false;
  if (g_cmdq.empty()) return false;
  out = g_cmdq.front();
  g_cmdq.pop_front();
  return true;
}

void PublishState(const State& s) {
  std::unique_lock<std::mutex> lk(g_state_mtx, std::try_to_lock);
  if (!lk.owns_lock()) return;
  g_state = s;
}

static State GetStateCopy() {
  std::lock_guard<std::mutex> lk(g_state_mtx);
  return g_state;
}

static std::string StateToJson(const State& s) {
  // Keep it simple and stable for the frontend
  std::ostringstream o;
  o.setf(std::ios::fixed);
  o.precision(6);

  auto dump6 = [&](const std::array<double,6>& a) {
    std::ostringstream x;
    x.setf(std::ios::fixed);
    x.precision(6);
    x << "[" << a[0] << "," << a[1] << "," << a[2] << "," << a[3] << "," << a[4] << "," << a[5] << "]";
    return x.str();
  };

  o << "{";
  o << "\"running\":" << (s.running ? "true" : "false") << ",";
  o << "\"op_mode\":\"" << s.op_mode << "\",";
  o << "\"cmd_fmt\":\"" << s.cmd_fmt << "\",";
  o << "\"ts_ms\":" << s.ts_ms << ",";
  o << "\"q\":" << dump6(s.q) << ",";
  o << "\"tcp\":" << dump6(s.tcp) << ",";
  o << "\"camera_pose\":" << dump6(s.camera_pose) << ",";
  o << "\"ethercat_connected\":" << (s.ethercat_connected ? "true" : "false") << ",";
  o << "\"camera_connected\":" << (s.camera_connected ? "true" : "false") << ",";
  o << "\"plc_connected\":" << (s.plc_connected ? "true" : "false");
  o << "}";
  return o.str();
}

static void HandleRequest(int fd, const std::string& method, const std::string& path, const std::string& body) {
  if (method == "OPTIONS") {
    SendAll(fd, HttpResp(204, "text/plain", ""));
    return;
  }

  if (method == "GET" && (path == "/" || path == "/index.html")) {
    auto html = ReadFile(g_index_path);
    if (html.empty()) {
      SendAll(fd, HttpResp(404, "text/plain", "index.html not found"));
      return;
    }
    SendAll(fd, HttpResp(200, "text/html; charset=utf-8", html));
    return;
  }

  if (method == "GET" && path == "/api/state") {
    State s = GetStateCopy();
    auto j = StateToJson(s);
    SendAll(fd, HttpResp(200, "application/json", j));
    return;
  }

  auto mk_ok = [&](){ SendAll(fd, HttpResp(200, "text/plain", "OK")); };

  if (method == "POST" && path == "/api/start") {
    Command c; c.type = CmdType::Start; c.ts_ms = NowMs();
    PushCmd(c); mk_ok(); return;
  }
  if (method == "POST" && path == "/api/stop") {
    Command c; c.type = CmdType::Stop; c.ts_ms = NowMs();
    PushCmd(c); mk_ok(); return;
  }
  if (method == "POST" && path == "/api/clear_fault") {
    Command c; c.type = CmdType::ClearFault; c.ts_ms = NowMs();
    PushCmd(c); mk_ok(); return;
  }
  if (method == "POST" && path == "/api/op_mode") {
    Command c; c.type = CmdType::SetOpMode; c.ts_ms = NowMs();
    ExtractStringField(body, "op_mode", c.op_mode);
    PushCmd(c); mk_ok(); return;
  }
  if (method == "POST" && path == "/api/run") {
    Command c; c.type = CmdType::Run; c.ts_ms = NowMs();
    ExtractStringField(body, "op_mode", c.op_mode);
    ExtractStringField(body, "cmd_fmt", c.cmd_fmt);
    ExtractArray6(body, "joint", c.joint);
    ExtractArray6(body, "pose", c.pose);
    PushCmd(c); mk_ok(); return;
  }

  // video placeholder
  if (method == "GET" && path == "/video_stub") {
    SendAll(fd, HttpResp(200, "text/plain", "video stub"));
    return;
  }

  SendAll(fd, HttpResp(404, "text/plain", "Not Found"));
}

static bool ReadHttpRequest(int fd, std::string& method, std::string& path, std::string& body) {
  // Read until headers complete
  std::string buf;
  buf.reserve(4096);

  auto recv_more = [&](std::string& dst)->bool{
    char tmp[2048];
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    dst.append(tmp, tmp + n);
    return true;
  };

  while (buf.find("\r\n\r\n") == std::string::npos) {
    if (!recv_more(buf)) return false;
    if (buf.size() > 64 * 1024) return false;
  }

  size_t header_end = buf.find("\r\n\r\n");
  std::string header = buf.substr(0, header_end);
  std::string rest = buf.substr(header_end + 4);

  // Parse request line
  {
    std::istringstream is(header);
    std::string line;
    if (!std::getline(is, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream ls(line);
    ls >> method >> path;
    if (method.empty() || path.empty()) return false;

    // Content-Length
    size_t content_len = 0;
    while (std::getline(is, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      auto pos = line.find(':');
      if (pos == std::string::npos) continue;
      std::string k = line.substr(0, pos);
      std::string v = line.substr(pos + 1);
      // trim
      while (!v.empty() && (v.front()==' ' || v.front()=='\t')) v.erase(v.begin());
      for (auto& c : k) c = (char)std::tolower(c);
      if (k == "content-length") {
        content_len = (size_t)std::strtoull(v.c_str(), nullptr, 10);
      }
    }

    // Read body
    body = rest;
    while (body.size() < content_len) {
      if (!recv_more(body)) return false;
      if (body.size() > 2 * 1024 * 1024) return false;
    }
    if (body.size() > content_len) body.resize(content_len);
  }

  return true;
}

static void ServerThread(uint16_t port) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) return;

  int opt = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = INADDR_ANY;
  addr.sin_port = htons(port);

  if (::bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
    ::close(listen_fd);
    return;
  }
  if (::listen(listen_fd, 16) != 0) {
    ::close(listen_fd);
    return;
  }

  g_running.store(true);

  while (g_running.load()) {
    sockaddr_in caddr{};
    socklen_t clen = sizeof(caddr);
    int cfd = ::accept(listen_fd, (sockaddr*)&caddr, &clen);
    if (cfd < 0) continue;

    // handle one request per connection
    std::string method, path, body;
    if (ReadHttpRequest(cfd, method, path, body)) {
      HandleRequest(cfd, method, path, body);
    } else {
      SendAll(cfd, HttpResp(400, "text/plain", "Bad Request"));
    }
    ::shutdown(cfd, SHUT_RDWR);
    ::close(cfd);
  }

  ::close(listen_fd);
}

bool Start(uint16_t port, const std::string& index_html_path) {
  g_index_path = index_html_path;
  std::thread(ServerThread, port).detach();
  return true;
}

} // namespace ui_min
