// Original code.
#include "http.h"
#include <arpa/inet.h>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace qe {

static const char* status_text(int s) {
    switch (s) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Status";
    }
}

bool HttpWriter::write_all(const std::string& s) {
    if (!ok_) return false;
    size_t off = 0;
    while (off < s.size()) {
#ifdef MSG_NOSIGNAL
        ssize_t n = ::send(fd_, s.data() + off, s.size() - off, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd_, s.data() + off, s.size() - off, 0);
#endif
        if (n <= 0) { ok_ = false; return false; }
        off += (size_t)n;
    }
    return true;
}

bool HttpWriter::respond(int status, const std::string& ct, const std::string& body) {
    started_ = true;
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\nContent-Type: " + ct +
                    "\r\nContent-Length: " + std::to_string(body.size()) +
                    "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    return write_all(h) && write_all(body);
}

bool HttpWriter::start_sse() {
    started_ = true;
    return write_all("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                     "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
}

bool HttpWriter::send_event(const std::string& data) { return write_all("data: " + data + "\n\n"); }

bool HttpWriter::peer_closed() {
    if (!ok_) return true;
    char c;
    ssize_t n = ::recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) { ok_ = false; return true; }
    return false;  // data waiting or nothing yet (EAGAIN): still open
}

static bool read_request(int fd, HttpRequest* req) {
    std::string buf;
    char tmp[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    std::string head = buf.substr(0, hdr_end);
    size_t line_end = head.find("\r\n");
    std::string first = head.substr(0, line_end);
    size_t sp1 = first.find(' '), sp2 = first.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req->method = first.substr(0, sp1);
    req->path = first.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t q = req->path.find('?');
    if (q != std::string::npos) req->path.resize(q);
    size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
    while (pos < head.size()) {
        size_t e = head.find("\r\n", pos);
        if (e == std::string::npos) e = head.size();
        std::string line = head.substr(pos, e - pos);
        size_t c = line.find(':');
        if (c != std::string::npos) {
            std::string k = line.substr(0, c), v = line.substr(c + 1);
            for (auto& ch : k) ch = (char)std::tolower((unsigned char)ch);
            while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(0, 1);
            req->headers[k] = v;
        }
        pos = e + 2;
    }
    size_t want = 0;
    auto it = req->headers.find("content-length");
    if (it != req->headers.end()) want = (size_t)std::strtoull(it->second.c_str(), nullptr, 10);
    if (want > (256u << 20)) return false;
    req->body = buf.substr(hdr_end + 4);
    while (req->body.size() < want) {
        ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        req->body.append(tmp, (size_t)n);
    }
    req->body.resize(std::min(req->body.size(), want));
    return true;
}

bool http_serve(const std::string& host, int port, HttpHandler handler) {
    std::signal(SIGPIPE, SIG_IGN);
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return false;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) return false;
    if (::bind(s, (sockaddr*)&addr, sizeof addr) != 0) { ::close(s); return false; }
    if (::listen(s, 64) != 0) { ::close(s); return false; }
    for (;;) {
        int c = ::accept(s, nullptr, nullptr);
        if (c < 0) continue;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE
        setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
        std::thread([c, handler]() {
            HttpRequest req;
            if (read_request(c, &req)) {
                HttpWriter w(c);
                handler(req, w);
                if (!w.responded()) w.respond(500, "application/json", "{\"error\":{\"message\":\"no response\"}}");
            }
            ::shutdown(c, SHUT_RDWR);
            ::close(c);
        }).detach();
    }
}

}  // namespace qe
