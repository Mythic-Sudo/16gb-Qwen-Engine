// Small HTTP/1.1 server over POSIX sockets: one thread per connection, Content-Length bodies,
// plain responses and Server-Sent Events streaming. Original code.
#pragma once
#include <functional>
#include <map>
#include <string>

namespace qe {

struct HttpRequest {
    std::string method, path, body;
    std::map<std::string, std::string> headers;  // lower-case keys
};

// Writer handed to handlers. Either call respond() once, or start_sse() then send_event() repeatedly.
class HttpWriter {
public:
    explicit HttpWriter(int fd) : fd_(fd) {}
    bool respond(int status, const std::string& content_type, const std::string& body);
    bool start_sse();
    bool send_event(const std::string& data);  // writes "data: <data>\n\n"
    bool alive() const { return ok_; }
    // the client closed its side (checked without writing; a request body is already read)
    bool peer_closed();
    bool responded() const { return started_; }

private:
    bool write_all(const std::string& s);
    int fd_;
    bool ok_ = true, started_ = false;
};

using HttpHandler = std::function<void(const HttpRequest&, HttpWriter&)>;

// Blocks forever serving on host:port. Returns false if the socket cannot be bound.
bool http_serve(const std::string& host, int port, HttpHandler handler);

}  // namespace qe
