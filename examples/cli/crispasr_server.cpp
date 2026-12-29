// crispasr_server.cpp — HTTP server with persistent model for all backends.
//
// Keeps the model loaded in memory between requests. Accepts audio via
// POST /inference (multipart file upload) and returns JSON transcription.
//
// Usage:
//   crispasr --server -m model.gguf [--port 8080] [--host 127.0.0.1]
//
// Endpoints:
//   POST /inference                   — transcribe (native JSON)
//   POST /v1/audio/transcriptions     — OpenAI-compatible endpoint
//   POST /v1/audio/speech             — TTS (OpenAI-compatible; CAP_TTS only)
//   POST /load                        — hot-swap model
//   GET  /health                      — server status
//   GET  /backends                    — list available backends
//   GET  /v1/models                   — OpenAI-compatible model list
//   GET  /v1/voices                   — list voices in --voice-dir (CAP_TTS only)
//
// Adapted from examples/server/server.cpp for multi-backend support.

#include "crispasr_backend.h"
#include "crispasr_lid.h"
#include "crispasr_lid_cli.h"
#include "crispasr_output.h"
#include "crispasr_model_mgr_cli.h"
#include "crispasr_vad_cli.h"
#include "whisper_params.h"

#include "common-crispasr.h" // read_audio_data
#include "crispasr_tts_chunking.h"
#include "crispasr_wav_writer.h"
#include "crispasr_worker_session.h" // PARAKEET_WORKER_ISOLATION subprocess model
#include "../server/httplib.h"
#include "../json.hpp"

#include <algorithm>
#include <cctype>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <io.h> // _mktemp_s
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h> // mkstemp, close, unlink

extern char** environ;
#endif

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Create a temporary file securely via mkstemp (POSIX) or _mktemp_s (Win).
// Writes `data` to it and returns the path. On failure returns "".
// The caller is responsible for calling std::remove() on the returned path.
static std::string write_temp_audio(const char* data, size_t size) {
#ifdef _WIN32
    char tmp_dir[MAX_PATH];
    if (!GetTempPathA(MAX_PATH, tmp_dir))
        return "";
    char tmp_path[MAX_PATH];
    if (!GetTempFileNameA(tmp_dir, "cra", 0, tmp_path))
        return "";
    std::ofstream f(tmp_path, std::ios::binary);
    if (!f)
        return "";
    f.write(data, (std::streamsize)size);
    f.close();
    return std::string(tmp_path);
#else
    char tmpl[] = "/tmp/crispasr-XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0)
        return "";
    // Write all data; retry on partial write.
    const char* p = data;
    size_t remaining = size;
    while (remaining > 0) {
        ssize_t n = ::write(fd, p, remaining);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            ::close(fd);
            ::unlink(tmpl);
            return "";
        }
        p += n;
        remaining -= (size_t)n;
    }
    ::close(fd);
    return std::string(tmpl);
#endif
}

// Read a form field as a trimmed string, or return a default.
static std::string form_string(const httplib::Request& req, const std::string& key, const std::string& def = "") {
    std::string v;
    if (req.has_file(key)) {
        v = req.get_file_value(key).content;
    } else if (req.has_param(key)) {
        v = req.get_param_value(key);
    } else {
        return def;
    }
    // Trim whitespace.
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
        v.erase(v.begin());
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t'))
        v.pop_back();
    return v.empty() ? def : v;
}

static std::string trim_copy(std::string v) {
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t' || v.front() == '\r' || v.front() == '\n'))
        v.erase(v.begin());
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\r' || v.back() == '\n'))
        v.pop_back();
    return v;
}

static std::vector<std::string> split_api_keys(const std::string& csv) {
    std::vector<std::string> keys;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim_copy(item);
        if (!item.empty())
            keys.push_back(item);
    }
    return keys;
}

static bool fixed_time_equal(const std::string& a, const std::string& b) {
    unsigned char diff = (unsigned char)(a.size() ^ b.size());
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i)
        diff |= (unsigned char)(a[i] ^ b[i]);
    return diff == 0 && a.size() == b.size();
}

static std::string request_api_key(const httplib::Request& req) {
    if (req.has_header("Authorization")) {
        const std::string value = trim_copy(req.get_header_value("Authorization"));
        const std::string prefix = "Bearer ";
        if (value.rfind(prefix, 0) == 0)
            return trim_copy(value.substr(prefix.size()));
    }
    if (req.has_header("X-API-Key"))
        return trim_copy(req.get_header_value("X-API-Key"));
    return "";
}

static bool is_authorized(const httplib::Request& req, const std::vector<std::string>& api_keys) {
    if (api_keys.empty())
        return true;
    const std::string key = request_api_key(req);
    if (key.empty())
        return false;
    for (const std::string& expected : api_keys)
        if (fixed_time_equal(key, expected))
            return true;
    return false;
}

// Parse a form field as float, returning `def` on missing or parse error.
static float form_float(const httplib::Request& req, const std::string& key, float def) {
    if (!req.has_file(key) && !req.has_param(key))
        return def;
    const std::string v = req.has_file(key) ? req.get_file_value(key).content : req.get_param_value(key);
    try {
        size_t pos = 0;
        float f = std::stof(v, &pos);
        // Reject trailing garbage like "0.5abc".
        if (pos != v.size())
            return def;
        return f;
    } catch (...) {
        return def;
    }
}

// JSON error response helper. Shape matches OpenAI's:
//   { "error": { "message": ..., "type": ..., "code": ..., "param": ... } }
// `code` is a stable machine-readable enum-string the client can switch on
// (e.g. "voice_not_found", "input_too_long"); `param` is the offending
// request field name (e.g. "voice", "input"). Both default to "" and are
// omitted from the JSON body when empty so the on-wire shape stays
// minimal for non-OpenAI consumers.
static void json_error(httplib::Response& res, int status, const std::string& message, const std::string& code = "",
                       const std::string& param = "") {
    res.status = status;
    std::string body =
        "{\"error\": {\"message\": \"" + crispasr_json_escape(message) + "\", \"type\": \"invalid_request_error\"";
    if (!code.empty())
        body += ", \"code\": \"" + crispasr_json_escape(code) + "\"";
    if (!param.empty())
        body += ", \"param\": \"" + crispasr_json_escape(param) + "\"";
    body += "}}";
    res.set_content(body, "application/json");
}

static void auth_error(httplib::Response& res) {
    res.status = 401;
    res.set_header("WWW-Authenticate", "Bearer");
    res.set_content("{\"error\": {\"message\": \"invalid or missing API key\", \"type\": \"invalid_api_key\"}}",
                    "application/json");
}

// Shared transcription result.
struct transcription_result {
    bool ok = false;
    std::string error;
    std::vector<crispasr_segment> segs;
    std::string language;
    double duration_s = 0.0;
    double elapsed_s = 0.0;
    bool preempted = false; // true if cancel_url signalled mid-transcription
};

// Poll an external cancel URL between chunks; treats unreachable / malformed
// URL as "not cancelled" so a flaky signal endpoint can never block STT.
// koblem signals between-chunk preemption when a higher-priority service
// (TTS/vision) needs the GPU — see api/src/stt.rs::apply_params().
static bool check_cancel(const std::string& cancel_url) {
    if (cancel_url.empty())
        return false;
    // Parse "http(s)://host:port/path" — httplib::Client wants scheme+host
    // separately from path. Cheap manual split (no URL escaping inside path
    // expected from koblem's signed-token format).
    auto scheme_end = cancel_url.find("://");
    if (scheme_end == std::string::npos)
        return false;
    auto host_start = scheme_end + 3;
    auto path_start = cancel_url.find('/', host_start);
    std::string host = (path_start == std::string::npos) ? cancel_url.substr(0, std::string::npos)
                                                         : cancel_url.substr(0, path_start);
    std::string path = (path_start == std::string::npos) ? "/" : cancel_url.substr(path_start);
    httplib::Client cli(host);
    cli.set_connection_timeout(2);
    cli.set_read_timeout(2);
    auto r = cli.Get(path);
    if (!r || r->status != 200)
        return false;
    try {
        auto body = nlohmann::json::parse(r->body);
        return body.value("cancelled", false);
    } catch (...) {
        return false;
    }
}

// Centre of the quietest 400 ms in pcm[lo, hi) (or of the whole range, if shorter), as a sample index.
// Window edges go here: see fill_word_gaps. Not the quietest 20 ms: noise-gated audiobooks hold ~1700
// digital-zero gaps of 10-80 ms an hour, most inside words (stop closures), and a cut there splits the
// word so each chunk finishes it - "rapidly. rapidly". On one gated book that was 11 doubled words at 129
// cuts; 400 ms took it to 1, with no change on ungated books.
static int quietest_point(const float* pcm, int n_samples, int lo, int hi) {
    const int hop = 160, win_hops = 40;
    lo = std::max(0, lo);
    hi = std::min(n_samples, hi);
    const int n_hops = (hi - lo) / hop;
    // Not (lo + hi) / 2: past 2^30 samples (18.6 h) the sum overflows, and GCC then drops the search and
    // returns 0, so the chunk length comes out as minus the file offset and the worker dies.
    if (n_hops <= 0)
        return std::clamp(lo + (hi - lo) / 2, 0, n_samples);
    std::vector<double> e(n_hops);
    for (int k = 0; k < n_hops; k++) {
        double s = 0.0;
        for (int i = lo + k * hop; i < lo + (k + 1) * hop; i++)
            s += (double)pcm[i] * pcm[i];
        e[k] = s;
    }
    const int w = std::min(win_hops, n_hops);
    double sum = 0.0;
    for (int k = 0; k < w; k++)
        sum += e[k];
    double best_e = sum;
    int best_k = 0;
    for (int k = 1; k + w <= n_hops; k++) {
        sum += e[k + w - 1] - e[k - 1];
        if (sum < best_e) {
            best_e = sum;
            best_k = k;
        }
    }
    return lo + best_k * hop + w * hop / 2;
}

// Rebuilds segs from a flat word and token list, re-cut into one segment per chunk_cs, in time order, as
// the main pass produces them.
static void resegment(std::vector<crispasr_segment>& segs, std::vector<crispasr_word> words,
                      std::vector<crispasr_token> tokens, int64_t end_cs, int64_t chunk_cs) {
    auto by_t0 = [](const auto& x, const auto& y) { return x.t0 < y.t0; };
    std::stable_sort(words.begin(), words.end(), by_t0);
    std::stable_sort(tokens.begin(), tokens.end(), by_t0);
    std::vector<crispasr_segment> out;
    const std::string speaker = segs.empty() ? std::string() : segs.front().speaker;
    size_t wi = 0, ti = 0;
    for (int64_t c0 = 0; c0 < end_cs || wi < words.size(); c0 += chunk_cs) {
        const int64_t c1 = c0 + chunk_cs;
        crispasr_segment sg;
        sg.speaker = speaker;
        for (; wi < words.size() && (words[wi].t0 < c1 || c1 >= end_cs); wi++) {
            if (!sg.text.empty())
                sg.text += ' ';
            sg.text += words[wi].text;
            sg.words.push_back(words[wi]);
        }
        for (; ti < tokens.size() && (tokens[ti].t0 < c1 || c1 >= end_cs); ti++)
            sg.tokens.push_back(tokens[ti]);
        if (sg.words.empty())
            continue;
        sg.t0 = sg.words.front().t0;
        sg.t1 = sg.words.back().t1;
        out.push_back(std::move(sg));
    }
    segs = std::move(out);
}

// Parakeet's encoder sometimes decides, deterministically for a given input window, that the rest of
// the window is silence: the joint then prefers blank by 3-18 logits on every frame and whole sentences
// of clear speech vanish until the window ends. The official ONNX weights through an independent decoder
// do the same, so it is the model, not the port. What triggers it is a window that starts mid-speech:
// over 30 s windows on four audiobooks, 16 of 390 starting at random points stalled, 0 of 300 whose
// start and end sat on the quietest 20 ms nearby (~19.7k words, none lost). So every window edge is put
// in a pause: the chunker cuts at the quietest point of the last 4 s, and this pass - a safety net for
// what still slips through - re-decodes each word gap of PARAKEET_GAP_RETRY_SEC (default 3, 0 disables)
// with up to three pause-snapped windows, keeps only the words that land inside the gap and recurses on
// what is still empty. Windows never exceed chunk_seconds, so peak VRAM is unchanged.
struct gap_fill_stats {
    int gaps = 0, retries = 0, words = 0;
    double audio_s = 0.0, elapsed_s = 0.0;
    bool cancelled = false, worker_died = false;
};

template <typename RunOne, typename Cancelled>
static gap_fill_stats fill_word_gaps(std::vector<crispasr_segment>& segs, const float* pcm, int n_samples,
                                     int chunk_samples, RunOne&& run_one, Cancelled&& cancelled) {
    gap_fill_stats st;
    double min_gap_s = 3.0;
    if (const char* e = std::getenv("PARAKEET_GAP_RETRY_SEC"))
        min_gap_s = std::atof(e);
    if (min_gap_s <= 0.0)
        return st;

    const int SR = 16000;
    const int64_t min_gap = (int64_t)(min_gap_s * 100.0);
    const int64_t end_cs = (int64_t)n_samples * 100 / SR;
    const int64_t chunk_cs = (int64_t)chunk_samples * 100 / SR;
    // Each variant snaps the window start into a different stretch around the gap start a (in cs, relative
    // to a) and the end into the pause just past the gap end b. The last starts inside the gap: it is the
    // only one that differs when the gap is a whole short upload.
    static const int64_t start_lo[] = {-50, -500, 100}, start_hi[] = {30, -150, 300};
    static const int64_t end_lo = 0, end_hi = 150;
    const int n_variants = 3;
    const int64_t max_lead = 500, max_trail = end_hi;

    std::vector<crispasr_word> words;
    std::vector<crispasr_token> tokens;
    for (const auto& sg : segs) {
        words.insert(words.end(), sg.words.begin(), sg.words.end());
        tokens.insert(tokens.end(), sg.tokens.begin(), sg.tokens.end());
    }
    // A backend without word timings can't place a fill.
    if (words.empty() && !segs.empty() && !segs.front().text.empty())
        return st;

    struct gap {
        int64_t a, b;
        int variant;
    };
    std::vector<gap> todo;
    auto push_gaps = [&](const std::vector<crispasr_word>& ws, int64_t a, int64_t b, int variant) {
        if (variant >= n_variants)
            return;
        int64_t prev = a;
        auto push = [&](int64_t ga, int64_t gb) {
            if (gb - ga < min_gap)
                return;
            // Split so a window plus its widest context still fits one chunk.
            const int64_t span = std::max<int64_t>(min_gap, chunk_cs - max_lead - max_trail);
            for (int64_t x = ga; x < gb; x += span)
                todo.push_back({x, std::min(gb, x + span), variant});
        };
        for (const auto& w : ws) {
            push(prev, w.t0);
            prev = std::max(prev, w.t1);
        }
        push(prev, b);
    };
    push_gaps(words, 0, end_cs, 0);
    st.gaps = (int)todo.size();

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<crispasr_word> new_words;
    std::vector<crispasr_token> new_tokens;
    // Bounds the work on music or silence; an all-empty window gets one full pass at the first variant.
    const int64_t max_retry_cs = std::max<int64_t>(6000, end_cs);
    int64_t retried_cs = 0;
    while (!todo.empty()) {
        const gap g = todo.back();
        todo.pop_back();
        if (retried_cs >= max_retry_cs)
            break;
        if (cancelled()) {
            st.cancelled = true;
            break;
        }
        auto window = [&](int v) {
            const int64_t a0 = std::max<int64_t>(0, g.a + start_lo[v]), a1 = std::max<int64_t>(0, g.a + start_hi[v]);
            const int s0 = a1 > a0 ? quietest_point(pcm, n_samples, (int)(a0 * SR / 100), (int)(a1 * SR / 100))
                                   : (int)(a0 * SR / 100);
            const int s1 = quietest_point(pcm, n_samples, (int)((g.b + end_lo) * SR / 100),
                                          (int)((g.b + end_hi) * SR / 100));
            return std::make_pair(s0, std::max(s1, std::min(n_samples, (int)(g.b * SR / 100))));
        };
        const auto [s0, s1] = window(g.variant);
        bool repeat = false;
        for (int v = 0; v < g.variant; v++)
            repeat = repeat || window(v) == std::make_pair(s0, s1);
        if (repeat || (int64_t)s0 * 100 / SR >= g.b || s1 - s0 < SR / 2) {
            if (g.variant + 1 < n_variants)
                todo.push_back({g.a, g.b, g.variant + 1});
            continue;
        }
        const int64_t wa = (int64_t)s0 * 100 / SR, wb = (int64_t)s1 * 100 / SR;
        bool died = false;
        auto got = run_one(pcm + s0, s1 - s0, wa, &died);
        st.retries++;
        retried_cs += wb - wa;
        if (died) {
            st.worker_died = true;
            break;
        }
        // A word belongs to the gap if its midpoint does; context words are already in the transcript.
        auto inside = [&](int64_t x0, int64_t x1) {
            const int64_t mid = (x0 + x1) / 2;
            return mid > g.a && mid < g.b;
        };
        std::vector<crispasr_word> kept;
        for (const auto& sg : got) {
            for (const auto& w : sg.words)
                if (inside(w.t0, w.t1))
                    kept.push_back(w);
            for (const auto& tk : sg.tokens)
                if (tk.t0 >= 0 && inside(tk.t0, tk.t1))
                    new_tokens.push_back(tk);
        }
        st.words += (int)kept.size();
        new_words.insert(new_words.end(), kept.begin(), kept.end());
        // A pause-snapped window that hears nothing means the gap is music or silence. Only a gap at the
        // start of the audio, whose window can't start in a pause, earns the other variants.
        if (!kept.empty() || g.a == 0)
            push_gaps(kept, g.a, g.b, g.variant + 1);
    }
    st.audio_s = retried_cs / 100.0;
    st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (new_words.empty())
        return st;

    words.insert(words.end(), new_words.begin(), new_words.end());
    tokens.insert(tokens.end(), new_tokens.begin(), new_tokens.end());
    resegment(segs, std::move(words), std::move(tokens), end_cs, chunk_cs);
    return st;
}

// A file longer than this is decoded and transcribed one window at a time: a whole 37 h book held as
// float PCM took 8.5 GB, and sample offsets are int, so past 37.2 h a single pass could not work at all.
static constexpr int k_window_seconds = 4 * 3600;
// Decoded past the window end so the chunk that crosses it still ends in a pause.
static constexpr int k_window_margin_seconds = 120;

#ifndef _WIN32
// Runs argv without a shell (any path is safe) and returns its stdout; false if it can't start or exits
// non-zero.
static bool run_capture(const std::vector<std::string>& args, std::string& out) {
    std::vector<char*> argv;
    for (const auto& a : args)
        argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    int fds[2];
    if (pipe2(fds, O_CLOEXEC) != 0)
        return false;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
    pid_t pid;
    const int rc = posix_spawnp(&pid, argv[0], &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (rc != 0) {
        close(fds[0]);
        return false;
    }
    out.clear();
    char buf[1 << 16];
    for (;;) {
        const ssize_t n = read(fds[0], buf, sizeof buf);
        if (n > 0)
            out.append(buf, (size_t)n);
        else if (n == 0 || errno != EINTR)
            break;
    }
    close(fds[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static double probe_duration_s(const std::string& path) {
    std::string out;
    if (!run_capture({"ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path},
                     out))
        return -1.0;
    return std::atof(out.c_str());
}

// Decodes [start_s, start_s + len_s) of the first audio stream to 16 kHz mono.
static bool decode_window(const std::string& path, double start_s, double len_s, std::vector<float>& pcm) {
    char ss[32], t[32];
    snprintf(ss, sizeof ss, "%.6f", start_s);
    snprintf(t, sizeof t, "%.6f", len_s);
    std::string out;
    if (!run_capture({"ffmpeg", "-nostdin", "-loglevel", "error", "-ss", ss, "-i", path, "-t", t, "-map", "0:a:0", "-f",
                      "s16le", "-ac", "1", "-ar", "16000", "-"},
                     out))
        return false;
    const size_t n = out.size() / sizeof(int16_t);
    pcm.resize(n);
    const int16_t* s16 = reinterpret_cast<const int16_t*>(out.data());
    for (size_t i = 0; i < n; i++)
        pcm[i] = (float)s16[i] / 32768.0f;
    return true;
}
#endif

// A chunk edge just before a word can leave that word on both sides of the cut: the chunk ending there
// hears its onset and finishes it, the next one hears it whole ("the west and and south"). Pause-snapped
// 400 ms cuts make that rare (3 in ~4 h of audiobooks), and the transcript itself flags it: the same word
// either side. The other seam error is a guess at how the sentence goes on, made in the pause the chunk ends
// in ("it was icy cold, and | It steamed"): an unpunctuated word, then a capital. Each such seam is re-decoded
// with ~10 s of context on both sides and the words around it replaced. Real repeats ("Yes. Yes,") come back
// as they were. On six audiobook hours this re-decodes 6% of seams (-4% speed) and halves the added words;
// re-decoding every seam gets nearly all of them but costs 42% and changes ~200 other words.
struct seam_check_stats {
    int checked = 0, changed = 0;
    bool cancelled = false, worker_died = false;
};

static std::string seam_key(const std::string& w) {
    std::string k;
    for (unsigned char c : w)
        if (std::isalnum(c) || c == '\'' || c >= 0x80)
            k += (char)std::tolower(c);
    return k;
}

static bool seam_suspect(const std::string& before, const std::string& after) {
    const std::string k = seam_key(after);
    if (k.empty())
        return false;
    if (k == seam_key(before))
        return true;
    const char last = before.empty() ? '.' : before.back();
    return (std::isalnum((unsigned char)last) || last == '\'') && std::isupper((unsigned char)after.front()) &&
           k != "i" && k.rfind("i'", 0) != 0;
}

template <typename RunOne, typename Cancelled>
static seam_check_stats recheck_seams(std::vector<crispasr_segment>& segs, const float* pcm, int n_samples,
                                      const std::vector<int>& seams, int chunk_samples, RunOne&& run_one,
                                      Cancelled&& cancelled) {
    seam_check_stats st;
    const int SR = 16000;
    // Context either side of the seam; the window stays within one chunk, so peak VRAM is unchanged.
    const int ctx = std::min(10 * SR, chunk_samples / 2 - SR);
    if (seams.empty() || ctx < 4 * SR)
        return st;
    std::vector<crispasr_word> words;
    std::vector<crispasr_token> tokens;
    for (const auto& sg : segs) {
        words.insert(words.end(), sg.words.begin(), sg.words.end());
        tokens.insert(tokens.end(), sg.tokens.begin(), sg.tokens.end());
    }
    if (words.empty())
        return st;
    auto by_t0 = [](const auto& x, const auto& y) { return x.t0 < y.t0; };
    std::stable_sort(words.begin(), words.end(), by_t0);
    std::stable_sort(tokens.begin(), tokens.end(), by_t0);
    bool any = false;
    for (int c : seams) {
        const int64_t c_cs = (int64_t)c * 100 / SR;
        auto it = std::lower_bound(words.begin(), words.end(), c_cs,
                                   [](const crispasr_word& w, int64_t t) { return w.t0 < t; });
        if (it == words.begin() || it == words.end())
            continue;
        if (!seam_suspect((it - 1)->text, it->text))
            continue;
        if (cancelled()) {
            st.cancelled = true;
            break;
        }
        const int s0 = quietest_point(pcm, n_samples, c - ctx - SR, c - ctx + SR);
        const int s1 = quietest_point(pcm, n_samples, c + ctx - SR, c + ctx + SR);
        // Splice edges: pauses well inside the window, so every replaced word had context on both sides.
        const int64_t p0 = (int64_t)quietest_point(pcm, n_samples, c - ctx * 6 / 10, c - ctx * 3 / 10) * 100 / SR;
        const int64_t p1 = (int64_t)quietest_point(pcm, n_samples, c + ctx * 3 / 10, c + ctx * 6 / 10) * 100 / SR;
        if (s1 - s0 < SR || p1 <= p0)
            continue;
        bool died = false;
        auto got = run_one(pcm + s0, s1 - s0, (int64_t)s0 * 100 / SR, &died);
        st.checked++;
        if (died) {
            st.worker_died = true;
            break;
        }
        auto inside = [&](int64_t x0, int64_t x1) {
            const int64_t mid = (x0 + x1) / 2;
            return mid >= p0 && mid <= p1;
        };
        std::vector<crispasr_word> nw;
        std::vector<crispasr_token> nt;
        for (const auto& sg : got) {
            for (const auto& w : sg.words)
                if (inside(w.t0, w.t1))
                    nw.push_back(w);
            for (const auto& tk : sg.tokens)
                if (tk.t0 >= 0 && inside(tk.t0, tk.t1))
                    nt.push_back(tk);
        }
        // Hearing nothing there is a failed decode, not a fix.
        if (nw.empty())
            continue;
        std::vector<crispasr_word> ow;
        for (const auto& w : words)
            if (!inside(w.t0, w.t1))
                ow.push_back(w);
        std::vector<crispasr_token> ot;
        for (const auto& tk : tokens)
            if (tk.t0 < 0 || !inside(tk.t0, tk.t1))
                ot.push_back(tk);
        ow.insert(ow.end(), nw.begin(), nw.end());
        ot.insert(ot.end(), nt.begin(), nt.end());
        std::stable_sort(ow.begin(), ow.end(), by_t0);
        std::stable_sort(ot.begin(), ot.end(), by_t0);
        words = std::move(ow);
        tokens = std::move(ot);
        st.changed++;
        any = true;
    }
    if (any)
        resegment(segs, std::move(words), std::move(tokens), (int64_t)n_samples * 100 / SR,
                  (int64_t)chunk_samples * 100 / SR);
    return st;
}

struct pcm_pass {
    std::vector<crispasr_segment> segs; // centiseconds from pcm[0]
    int consumed = 0;                   // samples transcribed; a pause cut unless it is the whole buffer
    bool preempted = false;
    std::string error;
};

// Transcribes pcm[0, n) in chunks cut at pauses, stopping at the first cut at or past stop_at, then
// re-decodes the word gaps up to that cut.
template <typename RunOne>
static pcm_pass transcribe_pcm(const float* pcm, int n_samples, int stop_at, int max_chunk_samples, int chunk_seconds,
                               const std::string& cancel_url, crispasr::WorkerSession* worker, RunOne&& run_one) {
    const int SR = 16000;
    pcm_pass out;
    bool worker_died = false;
    std::vector<int> seams; // chunk cuts, as sample offsets
    if (n_samples <= max_chunk_samples) {
        // Short audio — single pass; no cancel checkpoint mid-chunk
        // (the encoder owns the GPU for the duration of one transcribe
        // call and there's no cooperative preemption inside it).
        out.segs = run_one(pcm, n_samples, 0, &worker_died);
        out.consumed = n_samples;
        if (worker_died) {
            out.error = "worker died mid-transcribe: " + worker->last_error();
            return out;
        }
    } else {
        // Chunk long audio into fixed segments. Between chunks we yield
        // control long enough to poll cancel_url; if koblem signals
        // preemption we keep the partial transcript and bail.
        int n_chunks = (std::min(n_samples, stop_at + max_chunk_samples) + max_chunk_samples - 1) / max_chunk_samples;
        fprintf(stderr, "crispasr-server: chunking %.1fs audio into ~%d × <=%ds segments\n",
                (double)std::min(n_samples, stop_at) / SR, n_chunks, chunk_seconds);
        int chunk_idx = 0;
        int offset = 0;
        for (int chunk_len = 0; offset < n_samples && offset < stop_at; offset += chunk_len) {
            if (check_cancel(cancel_url)) {
                fprintf(stderr, "crispasr-server: cancel_url signalled preemption at chunk %d/%d\n", chunk_idx,
                        n_chunks);
                out.preempted = true;
                break;
            }
            chunk_len = std::min(max_chunk_samples, n_samples - offset);
            // Both ends of every chunk sit in a pause; see fill_word_gaps for why.
            if (offset + chunk_len < n_samples) {
                chunk_len = quietest_point(pcm, n_samples, offset + chunk_len - 4 * SR, offset + chunk_len) - offset;
                seams.push_back(offset + chunk_len);
            }
            int64_t t_offset_cs = (int64_t)((double)offset / SR * 100.0);
            auto tc0 = std::chrono::steady_clock::now();
            auto chunk_segs = run_one(pcm + offset, chunk_len, t_offset_cs, &worker_died);
            auto tc1 = std::chrono::steady_clock::now();
            double chunk_s = std::chrono::duration<double>(tc1 - tc0).count();
            out.segs.insert(out.segs.end(), chunk_segs.begin(), chunk_segs.end());
            chunk_idx++;
            fprintf(stderr, "crispasr-server: chunk %d/%d done (%.1fs audio in %.1fs)%s\n", chunk_idx, n_chunks,
                    chunk_len / (double)SR, chunk_s, worker_died ? " [WORKER DIED]" : "");
            if (worker_died) {
                out.error = "worker died at chunk " + std::to_string(chunk_idx) + "/" + std::to_string(n_chunks) +
                            ": " + worker->last_error();
                return out;
            }
        }
        out.consumed = offset;
    }

    // A cut at or past `consumed` is where the next window starts; its check belongs to that window.
    while (!seams.empty() && seams.back() >= out.consumed)
        seams.pop_back();
    if (!out.preempted && !seams.empty()) {
        auto ss = recheck_seams(out.segs, pcm, out.consumed, seams, max_chunk_samples, run_one,
                                [&] { return check_cancel(cancel_url); });
        if (ss.checked)
            fprintf(stderr, "crispasr-server: seam check: %d of %zu seams re-decoded, %d changed\n", ss.checked,
                    seams.size(), ss.changed);
        if (ss.worker_died) {
            out.error = "worker died during seam check: " + worker->last_error();
            return out;
        }
        out.preempted = ss.cancelled;
    }

    if (!out.preempted) {
        auto gs = fill_word_gaps(out.segs, pcm, out.consumed, max_chunk_samples, run_one,
                                 [&] { return check_cancel(cancel_url); });
        if (gs.gaps)
            fprintf(stderr,
                    "crispasr-server: gap fill: %d gaps >= threshold, %d retries over %.1fs audio, +%d words "
                    "in %.2fs\n",
                    gs.gaps, gs.retries, gs.audio_s, gs.words, gs.elapsed_s);
        if (gs.worker_died) {
            out.error = "worker died during gap fill: " + worker->last_error();
            return out;
        }
        out.preempted = gs.cancelled;
    }
    return out;
}

static void shift_segments(std::vector<crispasr_segment>& segs, int64_t cs) {
    for (auto& sg : segs) {
        sg.t0 += cs;
        sg.t1 += cs;
        for (auto& w : sg.words) {
            w.t0 += cs;
            w.t1 += cs;
        }
        for (auto& tk : sg.tokens) {
            if (tk.t0 >= 0)
                tk.t0 += cs;
            if (tk.t1 >= 0)
                tk.t1 += cs;
            if (tk.t_dtw >= 0)
                tk.t_dtw += cs;
        }
    }
}

// Decode audio from a path on disk and transcribe it. Caller is responsible
// for placing audio at `audio_path` (either a real file_path or a temp file
// written from a multipart upload). Acquires model_mutex itself (per chunk in worker mode).
//
// Between chunks the loop polls cancel_url; on a cancel signal it sets
// preempted=true and returns whatever has transcribed so far. Useful when
// a higher-priority GPU consumer (TTS, vision) preempts the STT job and we
// don't want to discard partial work.
//
// Exactly one of `backend` / `worker` is set. `worker`-mode forwards the
// transcribe call over IPC to a subprocess that owns the CUDA context;
// the chunking + cancel polling stays here so /unload (SIGKILL of the
// worker) reclaims VRAM the same way regardless of mode.
static transcription_result do_transcribe(const std::string& audio_path, CrispasrBackend* backend,
                                          crispasr::WorkerSession* worker, std::mutex& model_mutex,
                                          std::shared_mutex& file_jobs, whisper_params rp,
                                          const std::string& cancel_url) {
    transcription_result result;
    result.language = rp.language;

    if (rp.verbose)
        fprintf(stderr, "crispasr-server: processing '%s'\n", audio_path.c_str());

    // Auto-chunk long audio to prevent OOM (#27).
    // Most backends have O(T²) attention in the encoder — 30s chunks keep
    // memory bounded. The CLI does this via --vad / --chunk-seconds.
    const int SR = 16000;
    const int max_chunk_samples = rp.chunk_seconds * SR; // default 30s = 480000

    // run_one returns segments + a worker-died flag. In worker mode, after
    // each call we sample worker->is_alive() to distinguish "real empty
    // result" (silent chunk) from "worker died and the call returned {}".
    // Without this distinction the chunked path used to silently swallow
    // worker death and return a partial transcript flagged ok=true.
    //
    // Worker mode takes model_mutex per chunk, not per file, so live /v1/stream feeds interleave
    // with a long file job and wait at most one chunk. In-process mode holds it for the whole file:
    // /unload frees `backend` outright, and this raw pointer must not outlive it mid-file.
    // file_jobs (shared here, exclusive in /unload, /load and the idle watchdog) keeps the old
    // guarantee that an unload waits for a running file job instead of landing between chunks.
    auto run_one = [&](const float* p, int n, int64_t t_off_cs, bool* worker_died) {
        std::unique_lock<std::mutex> chunk_lock(model_mutex, std::defer_lock);
        if (worker)
            chunk_lock.lock();
        std::vector<crispasr_segment> segs =
            worker ? worker->transcribe(p, n, t_off_cs, rp) : backend->transcribe(p, n, t_off_cs, rp);
        *worker_died = worker && !worker->is_alive();
        return segs;
    };
    auto finish = [&](const pcm_pass& pass, std::chrono::steady_clock::time_point t0) {
        result.error = pass.error;
        result.preempted = pass.preempted;
        result.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        result.ok = pass.error.empty();
    };

#ifndef _WIN32
    const double probed_s = rp.diarize ? -1.0 : probe_duration_s(audio_path);
    if (probed_s > k_window_seconds + k_window_margin_seconds) {
        fprintf(stderr, "crispasr-server: %.1fs audio, transcribing in %d s windows\n", probed_s, k_window_seconds);
        result.duration_s = probed_s;
        std::shared_lock<std::shared_mutex> job_lock(file_jobs);
        std::unique_lock<std::mutex> file_lock(model_mutex, std::defer_lock);
        if (!worker)
            file_lock.lock();
        const auto t0 = std::chrono::steady_clock::now();
        const int window = k_window_seconds * SR, span = (k_window_seconds + k_window_margin_seconds) * SR;
        pcm_pass all;
        // Each window starts exactly where the last one's final chunk ended, so every seam is a pause cut.
        for (int64_t start = 0;;) {
            std::vector<float> pcm;
            if (!decode_window(audio_path, (double)start / SR, (double)span / SR, pcm)) {
                all.error = "failed to decode audio at " + std::to_string(start / SR) + " s";
                finish(all, t0);
                return result;
            }
            if (pcm.empty())
                break;
            const int n = (int)pcm.size();
            const bool last = n < span - SR;
            pcm_pass pass = transcribe_pcm(pcm.data(), n, last ? n : window, max_chunk_samples, rp.chunk_seconds,
                                           cancel_url, worker, run_one);
            shift_segments(pass.segs, start * 100 / SR);
            all.segs.insert(all.segs.end(), pass.segs.begin(), pass.segs.end());
            all.error = pass.error;
            all.preempted = pass.preempted;
            if (last || pass.preempted || !pass.error.empty() || pass.consumed <= 0)
                break;
            start += pass.consumed;
        }
        result.segs = std::move(all.segs);
        finish(all, t0);
        return result;
    }
#endif

    // Decode audio directly from the provided path.
    std::vector<float> pcmf32;
    std::vector<std::vector<float>> pcmf32s;
    if (!read_audio_data(audio_path, pcmf32, pcmf32s, rp.diarize)) {
        result.error = "failed to decode audio (unsupported format or corrupt file)";
        return result;
    }

    if (pcmf32.empty()) {
        result.error = "audio file contains no samples";
        return result;
    }

    result.duration_s = (double)pcmf32.size() / 16000.0;

    // Sample offsets are int; refuse rather than wrap (2^31 samples is 37.2 h). Only reachable when the
    // windowed path above can't run (no ffprobe, or diarization).
    if (pcmf32.size() > (size_t)std::numeric_limits<int>::max() - (size_t)max_chunk_samples) {
        result.error = "audio too long: " + std::to_string((int)(result.duration_s / 3600.0)) +
                       " h exceeds the 37 h single-pass limit";
        return result;
    }

    std::shared_lock<std::shared_mutex> job_lock(file_jobs);
    std::unique_lock<std::mutex> file_lock(model_mutex, std::defer_lock);
    if (!worker)
        file_lock.lock();
    const auto t0 = std::chrono::steady_clock::now();
    const int n_samples = (int)pcmf32.size();
    pcm_pass pass =
        transcribe_pcm(pcmf32.data(), n_samples, n_samples, max_chunk_samples, rp.chunk_seconds, cancel_url, worker,
                       run_one);
    result.segs = std::move(pass.segs);
    finish(pass, t0);
    return result;
}

// crispasr_make_wav_int16 lives in crispasr_wav_writer.h so the unit
// tests can exercise it without linking the server translation unit.

// ---------------------------------------------------------------------------
// Server entry point
// ---------------------------------------------------------------------------

int crispasr_run_server(whisper_params& params, const std::string& host, int port) {
    using namespace httplib;

    std::vector<std::string> api_keys = split_api_keys(params.server_api_keys);
    if (const char* env_keys = getenv("CRISPASR_API_KEYS")) {
        std::vector<std::string> more = split_api_keys(env_keys);
        api_keys.insert(api_keys.end(), more.begin(), more.end());
    }

    std::unique_ptr<CrispasrBackend> backend;
    std::mutex model_mutex;
    std::shared_mutex file_jobs; // see do_transcribe; lock order: file_jobs before model_mutex
    std::atomic<int> file_jobs_active{0}; // reported as "busy" in /v1/gpu/status
    std::atomic<bool> ready{false};
    // model_loaded distinguishes "we have a backend instance holding GPU
    // memory" from ready (which goes false during /load swaps as well).
    // /unload sets both to false; lazy-load enters service with both false.
    std::atomic<bool> model_loaded{false};
    std::atomic<int64_t> last_request_ms{0};
    std::string backend_name = params.backend;

    // Worker-isolation: when PARAKEET_WORKER_ISOLATION=1, the parent process
    // never touches CUDA. A subprocess holds the model + ggml-cuda primary
    // context; on /unload we SIGKILL it and the entire context (cuBLAS
    // workspace, cubin/PTX cache, driver state) goes with it — that's the
    // only way to return nvidia-smi to the pre-load floor without exiting
    // the parent. Mirrors qwen3-tts.cpp QWEN3_TTS_WORKER_ISOLATION semantics.
    std::unique_ptr<crispasr::WorkerSession> worker;
    bool worker_iso = false;
    if (const char* env = std::getenv("PARAKEET_WORKER_ISOLATION")) {
        worker_iso = env[0] && env[0] != '0';
    }
    // Forward CLI args (sans `--worker`) so the child sees the same model /
    // backend / -t / etc. options. Note: the parent's argv isn't visible
    // here; the child re-runs cli.cpp main() and re-parses these. We can't
    // round-trip every CLI flag without argv, so the worker leans entirely
    // on LOAD_REQ params for its config — extra_argv is empty. The worker
    // mode in cli.cpp branches before whisper_params_parse, so flags we
    // don't propagate are simply skipped (params come over LOAD_REQ).
    std::vector<std::string> worker_extra_argv;
    if (worker_iso) {
        // argv[0] for the spawn must point at the running binary on disk.
        // /proc/self/exe is the canonical Linux source; readlink at runtime
        // because $0 / argv[0] aren't reliable when invoked through a
        // shell wrapper (Dockerfile uses `/bin/sh -c "exec /usr/local/bin/crispasr ..."`).
        char self_path[4096] = {0};
        ssize_t n = -1;
#if !defined(_WIN32)
        n = ::readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
#endif
        if (n <= 0) {
            // Fallback: hard-code the docker entrypoint path. If it doesn't
            // exist the worker fails-soft on next /inference (no isolation).
            std::strncpy(self_path, "/usr/local/bin/crispasr", sizeof(self_path) - 1);
        }
        worker = std::make_unique<crispasr::WorkerSession>(self_path, worker_extra_argv);
        if (const char* g = std::getenv("WORKER_DEFAULT_GPU")) {
            worker->set_default_gpu(g);
            fprintf(stderr, "crispasr-server: default GPU = %s\n", g);
        }
        fprintf(stderr, "crispasr-server: PARAKEET_WORKER_ISOLATION=1 — model loads in subprocess (argv0=%s)\n",
                self_path);
    }

    // Ecosystem env knobs — keep load semantics matching the python parakeet-stt
    // service (kobbler/docker/parakeet-stt/) so koblem's GPU gate sees the same
    // load/idle behavior on either backend.
    const bool lazy_load = []() {
        const char* v = getenv("PARAKEET_LAZY_LOAD");
        if (!v)
            return false;
        std::string s = v;
        return s == "1" || s == "true" || s == "TRUE" || s == "yes" || s == "YES";
    }();
    const int idle_unload_seconds = []() {
        const char* v = getenv("PARAKEET_IDLE_UNLOAD_SECONDS");
        if (!v || !*v)
            return 300;
        try {
            return std::stoi(v);
        } catch (...) {
            return 300;
        }
    }();

    // Resolve the model + backend name without committing GPU memory.
    // Splitting resolve from init lets lazy mode advertise the model via
    // /v1/models even when nothing is loaded yet.
    auto resolve_model_into_params = [&](whisper_params& p, std::string& out_backend_name) -> bool {
        const bool model_is_auto = p.model == "auto" || p.model == "default";
        if (out_backend_name.empty() || out_backend_name == "auto") {
            if (model_is_auto) {
                out_backend_name = "whisper";
                if (!p.no_prints)
                    fprintf(stderr, "crispasr-server: -m auto with no backend — defaulting to whisper\n");
            } else {
                out_backend_name = crispasr_detect_backend_from_gguf(p.model);
            }
        }
        if (out_backend_name.empty()) {
            fprintf(stderr, "crispasr-server: cannot detect backend from '%s'\n", p.model.c_str());
            return false;
        }
        const std::string resolved = crispasr_resolve_model_cli(p.model, out_backend_name, p.no_prints, p.cache_dir,
                                                                p.auto_download || model_is_auto, p.model_quant);
        if (resolved.empty()) {
            fprintf(stderr, "crispasr-server: failed to resolve model '%s' for backend '%s'\n", p.model.c_str(),
                    out_backend_name.c_str());
            return false;
        }
        p.model = resolved;
        return true;
    };

    auto build_worker_cfg = [&]() {
        crispasr::WorkerLoadConfig cfg;
        cfg.backend = backend_name;
        cfg.model = params.model;
        cfg.model_quant = params.model_quant;
        cfg.verbose = params.verbose;
        cfg.use_gpu = params.use_gpu;
        cfg.gpu_device = params.gpu_device;
        cfg.flash_attn = params.flash_attn;
        cfg.init_params = params;
        return cfg;
    };

    // Materialize the backend (allocates GPU memory). Caller holds model_mutex.
    // Builds a fresh backend before dropping any existing one so a failed
    // load on hot-swap leaves the prior model in place. The `ready` flag
    // is only flipped during the brief window where backend is being
    // assigned; new requests block on model_mutex through that window.
    //
    // In worker-isolation mode this path runs ensure_loaded() on the worker
    // session, which spawns the subprocess (or kills+respawns if cfg
    // changed) and sends LOAD_REQ. The parent stays CUDA-free.
    auto load_backend_locked = [&]() -> bool {
        if (worker) {
            ready.store(false);
            if (!worker->ensure_loaded(build_worker_cfg())) {
                fprintf(stderr, "crispasr-server: worker LOAD_REQ failed: %s\n", worker->last_error().c_str());
                return false;
            }
            model_loaded.store(true);
            ready.store(true);
            fprintf(stderr, "crispasr-server: worker pid=%d loaded backend '%s', model '%s'\n", (int)worker->pid(),
                    worker->backend_name().c_str(), params.model.c_str());
            return true;
        }
        auto nb = crispasr_create_backend(backend_name);
        if (!nb || !nb->init(params)) {
            fprintf(stderr, "crispasr-server: failed to init backend '%s'\n", backend_name.c_str());
            return false;
        }
        ready.store(false);
        backend = std::move(nb); // dtor of previous backend frees prior GPU memory
        model_loaded.store(true);
        ready.store(true);
        fprintf(stderr, "crispasr-server: backend '%s' loaded, model '%s'\n", backend_name.c_str(),
                params.model.c_str());
        return true;
    };

    // Tear down the backend and free GPU memory. Caller holds model_mutex.
    //
    // - In-process mode: CrispasrBackend's dtor calls shutdown() / the
    //   backend's free routine, releasing the explicit CUDA allocations.
    //   The CUDA primary context (cuBLAS workspace, cubin/PTX cache, driver
    //   runtime state — 100-400 MiB) sticks until this process exits;
    //   that's the residual visible on nvidia-smi after /unload.
    // - Worker-isolation mode: SIGKILL the subprocess. The kernel reaps
    //   the entire CUDA context with the process; nvidia-smi returns to
    //   the pre-load floor instantly.
    auto free_backend_locked = [&]() {
        ready.store(false);
        if (worker) {
            worker->shutdown();
        } else {
            backend.reset();
        }
        model_loaded.store(false);
        fprintf(stderr, "crispasr-server: backend unloaded%s\n", worker ? " (worker SIGKILLed)" : "");
    };

    if (!resolve_model_into_params(params, backend_name))
        return 1;

    if (lazy_load) {
        fprintf(stderr, "crispasr-server: PARAKEET_LAZY_LOAD=1 — deferring model load until first request\n");
    } else {
        std::lock_guard<std::mutex> lock(model_mutex);
        if (!load_backend_locked())
            return 1;
    }

    auto touch_last_request = [&]() {
        last_request_ms.store(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
    };

    // Ensure backend is loaded (lazy path). Returns true if ready to serve.
    // Sets a 503 on `res` and returns false on failure so callers can early-out.
    //
    // Worker mode caveat: model_loaded is a parent-side hint; if the worker
    // dies out-of-band (SIGKILL, SEGV, OOM) the hint stays true. So in
    // worker mode we additionally check worker->is_alive() (which actively
    // reaps a dead child) and force a respawn. Without this, the next
    // request would dispatch to a stale fd and silently return empty.
    auto ensure_loaded = [&](Response& res) -> bool {
        const bool worker_dead = worker && !worker->is_alive();
        if (model_loaded.load() && ready.load() && !worker_dead)
            return true;
        if (!lazy_load && !worker_dead) {
            // Non-lazy server: model is genuinely still loading or failed.
            json_error(res, 503, "model is still loading");
            return false;
        }
        std::lock_guard<std::mutex> lock(model_mutex);
        // Re-check under lock — another request may have respawned.
        if (model_loaded.load() && ready.load() && (!worker || worker->is_alive()))
            return true;
        if (worker && !worker->is_alive()) {
            // Force a clean respawn: model_loaded is stale.
            model_loaded.store(false);
            ready.store(false);
        }
        if (!load_backend_locked()) {
            json_error(res, 503, "failed to load model");
            return false;
        }
        return true;
    };

    Server svr;

    // CORS support — opt-in via --cors-origin. Browser clients calling our
    // /v1/* endpoints from a different origin need:
    //   1. Access-Control-Allow-Origin on every response (set on each route)
    //   2. A 204 reply to OPTIONS preflights with Allow-{Methods,Headers}
    // The pre-routing handler runs on every request before route dispatch:
    //   1) Inject Content-Length: 0 on body-less POST/PUT/PATCH so the
    //      body-read loop in cpp-httplib v0.20 doesn't deadlock for 5s
    //      (read_content_without_length spins on strm.read() until the
    //      keep-alive timeout drops the connection, then returns 400).
    //      /unload, /load, and other admin endpoints are body-less by
    //      design — internal callers (koblem, curl without -d) hit this.
    //   2) Apply CORS headers + short-circuit OPTIONS preflight when
    //      CORS is enabled.
    const std::string cors_origin = params.server_cors_origin;
    svr.set_pre_routing_handler([cors_origin](const Request& req, Response& res) {
        if ((req.method == "POST" || req.method == "PUT" || req.method == "PATCH") &&
            !req.has_header("Content-Length") &&
            req.get_header_value("Transfer-Encoding") != "chunked") {
            const_cast<Request&>(req).set_header("Content-Length", "0");
        }
        if (!cors_origin.empty()) {
            res.set_header("Access-Control-Allow-Origin", cors_origin);
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key");
            res.set_header("Access-Control-Max-Age", "86400");
            if (req.method == "OPTIONS") {
                res.status = 204;
                return Server::HandlerResponse::Handled;
            }
        }
        return Server::HandlerResponse::Unhandled;
    });
    if (!cors_origin.empty()) {
        fprintf(stderr, "crispasr-server: CORS enabled (Allow-Origin: %s)\n", cors_origin.c_str());
    }

    auto require_auth = [&](const Request& req, Response& res) -> bool {
        if (is_authorized(req, api_keys))
            return true;
        auth_error(res);
        return false;
    };

    // -----------------------------------------------------------------------
    // POST /inference — native CrispASR transcription endpoint
    // -----------------------------------------------------------------------
    svr.Post("/inference", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        touch_last_request();
        if (worker) worker->set_next_gpu(req.has_file("gpu") ? req.get_file_value("gpu").content
                                                             : req.get_param_value("gpu"));
        if (!ensure_loaded(res))
            return;

        // Audio source: either multipart upload (`file`) or server-side path
        // (`file_path`, kobbler-style — koblem mounts kobbler media into the
        // container and passes the path to skip multi-GB multipart uploads).
        std::string audio_path;
        bool tmp_owned = false;
        const std::string file_path = form_string(req, "file_path");
        if (!file_path.empty()) {
            audio_path = file_path;
        } else if (req.has_file("file")) {
            auto audio_file = req.get_file_value("file");
            fprintf(stderr, "crispasr-server: /inference received '%s' (%zu bytes)\n", audio_file.filename.c_str(),
                    audio_file.content.size());
            audio_path = write_temp_audio(audio_file.content.data(), audio_file.content.size());
            if (audio_path.empty()) {
                json_error(res, 500, "failed to create temporary file for audio");
                return;
            }
            tmp_owned = true;
        } else {
            json_error(res, 400, "missing audio: provide multipart 'file' or form 'file_path'");
            return;
        }

        // Per-request parameter overrides.
        whisper_params rp = params;
        rp.language = form_string(req, "language", rp.language);

        const std::string cancel_url = form_string(req, "cancel_url");
        file_jobs_active++;
        auto result = do_transcribe(audio_path, backend.get(), worker.get(), model_mutex, file_jobs, rp, cancel_url);
        file_jobs_active--;
        if (tmp_owned)
            std::remove(audio_path.c_str());

        if (!result.ok) {
            json_error(res, 400, result.error);
            return;
        }

        fprintf(stderr, "crispasr-server: transcribed %.1fs audio in %.2fs (%.1fx realtime)%s\n", result.duration_s,
                result.elapsed_s, result.elapsed_s > 0 ? result.duration_s / result.elapsed_s : 0.0,
                result.preempted ? " [preempted]" : "");

        std::string json = crispasr_segments_to_native_json(result.segs, backend_name, result.duration_s);
        res.set_content(json, "application/json");
        touch_last_request();
    });

    // -----------------------------------------------------------------------
    // POST /v1/audio/transcriptions — OpenAI-compatible endpoint
    //
    // Accepts OpenAI fields plus kobbler-ecosystem extensions:
    //   file                       (optional) — audio file (multipart upload)
    //   file_path                  (optional, kobbler) — server-side path
    //   model                      (optional) — ignored (we use the loaded model)
    //   language                   (optional) — ISO-639-1 code
    //   prompt                     (optional) — initial prompt / context
    //   response_format            (optional) — json|verbose_json|text|srt|vtt|kobbler
    //   temperature                (optional) — sampling temperature
    //   timestamp_granularities[]  (optional) — word|segment (verbose_json)
    //   timestamp_granularity      (optional, kobbler) — segment|word|char
    //   beam_size                  (optional, kobbler) — silently ignored by parakeet (greedy TDT)
    //   cancel_url                 (optional, kobbler) — between-chunks GPU preemption signal
    //
    // One of `file` or `file_path` is required. Kobbler clients use file_path
    // to skip multi-GB multipart uploads when the audio is already mounted
    // into the container.
    // -----------------------------------------------------------------------
    svr.Post("/v1/audio/transcriptions", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        touch_last_request();
        // Per-request GPU target (gate placement) — relocates on next ensure.
        if (worker) worker->set_next_gpu(req.has_file("gpu") ? req.get_file_value("gpu").content
                                                             : req.get_param_value("gpu"));
        if (!ensure_loaded(res))
            return;

        // Audio source: file_path (kobbler) takes precedence over multipart file.
        std::string audio_path;
        bool tmp_owned = false;
        const std::string file_path = form_string(req, "file_path");
        if (!file_path.empty()) {
            audio_path = file_path;
            fprintf(stderr, "crispasr-server: /v1/audio/transcriptions file_path='%s'\n", audio_path.c_str());
        } else if (req.has_file("file")) {
            auto audio_file = req.get_file_value("file");
            fprintf(stderr, "crispasr-server: /v1/audio/transcriptions received '%s' (%zu bytes)\n",
                    audio_file.filename.c_str(), audio_file.content.size());
            audio_path = write_temp_audio(audio_file.content.data(), audio_file.content.size());
            if (audio_path.empty()) {
                json_error(res, 500, "failed to create temporary file for audio");
                return;
            }
            tmp_owned = true;
        } else {
            json_error(res, 400, "missing audio: provide multipart 'file' or form 'file_path'");
            return;
        }

        // Parse OpenAI form fields.
        std::string language = form_string(req, "language", params.language);
        std::string prompt = form_string(req, "prompt", "");
        float temperature = form_float(req, "temperature", params.temperature);

        // Kobbler extensions. Koblem clients identify themselves implicitly via
        // these fields — koblem's stt.rs::apply_params only ever populates them
        // — so we use their presence to select the kobbler response shape when
        // response_format isn't explicitly set. OpenAI clients (which send
        // multipart `file` and never these extras) get the OpenAI default.
        std::string granularity = form_string(req, "timestamp_granularity", "segment");
        const std::string cancel_url = form_string(req, "cancel_url");
        const bool kobbler_hint = !file_path.empty() || !cancel_url.empty() ||
                                  req.has_param("timestamp_granularity") || req.has_file("timestamp_granularity") ||
                                  req.has_param("beam_size") || req.has_file("beam_size");
        std::string response_format = form_string(req, "response_format", kobbler_hint ? "kobbler" : "json");

        // Validate response_format early.
        if (response_format != "json" && response_format != "verbose_json" && response_format != "text" &&
            response_format != "srt" && response_format != "vtt" && response_format != "kobbler") {
            if (tmp_owned)
                std::remove(audio_path.c_str());
            json_error(res, 400,
                       "invalid response_format '" + response_format +
                           "'; must be one of: json, verbose_json, text, srt, vtt, kobbler");
            return;
        }

        // Build per-request params.
        whisper_params rp = params;
        rp.language = language;
        rp.temperature = temperature;
        if (!prompt.empty())
            rp.prompt = prompt;

        file_jobs_active++;
        auto result = do_transcribe(audio_path, backend.get(), worker.get(), model_mutex, file_jobs, rp, cancel_url);
        file_jobs_active--;
        if (tmp_owned)
            std::remove(audio_path.c_str());

        if (!result.ok) {
            json_error(res, 400, result.error);
            return;
        }

        fprintf(stderr, "crispasr-server: transcribed %.1fs audio in %.2fs (%.1fx realtime), format=%s%s\n",
                result.duration_s, result.elapsed_s, result.elapsed_s > 0 ? result.duration_s / result.elapsed_s : 0.0,
                response_format.c_str(), result.preempted ? " [preempted]" : "");

        // Format response.
        if (response_format == "text") {
            res.set_content(crispasr_segments_to_text(result.segs), "text/plain; charset=utf-8");
        } else if (response_format == "srt") {
            res.set_content(crispasr_segments_to_srt(result.segs), "application/x-subrip; charset=utf-8");
        } else if (response_format == "vtt") {
            res.set_content(crispasr_segments_to_vtt(result.segs), "text/vtt; charset=utf-8");
        } else if (response_format == "verbose_json") {
            std::string task = rp.translate ? "translate" : "transcribe";
            res.set_content(
                crispasr_segments_to_openai_verbose_json(result.segs, result.duration_s, language, task, temperature),
                "application/json");
        } else if (response_format == "kobbler") {
            res.set_content(crispasr_segments_to_kobbler_json(result.segs, granularity, language, result.preempted),
                            "application/json");
        } else {
            // Default: json — {"text": "..."}
            res.set_content(crispasr_segments_to_openai_json(result.segs), "application/json");
        }
        touch_last_request();
    });

    // -----------------------------------------------------------------------
    // Windowed streaming (CAP_STREAM backends)
    //
    //   POST   /v1/stream                 {chunk_sec, right_sec, left_sec, vad_threshold} (all
    //                                     optional) → {"id"}. vad_threshold > 0 skips windows with no
    //                                     speech (FireRedVAD, PARAKEET_STREAM_VAD_MODEL); deltas then
    //                                     carry "windows": {encoded, skipped, gated}
    //   POST   /v1/stream/<id>/audio      body = raw s16le 16 kHz mono PCM, any length
    //                                     ?final=1 flushes and closes; ?partial=1 adds the
    //                                     uncommitted lookahead text, ?partial=2 re-encodes up
    //                                     to the newest sample first (ask when speech stops)
    //                                     → {"text": committed delta, "partial", "words", "done"}
    //   DELETE /v1/stream/<id>
    //
    // Streams live in the worker, so a worker restart (unload, GPU relocation, crash) ends them:
    // feeds then get 410 and the client opens a new stream. Streams idle for 120 s are dropped.
    // While any stream is live, /unload answers 409 unless ?force=1 (keeps the GPU gate off it).
    // Feed bodies must be sent as application/octet-stream: httplib caps form-encoded bodies
    // (curl --data-binary's default) at 8 KiB.
    // Feeds share model_mutex with file transcription, which takes it per 30 s chunk, so a feed
    // waits at most one chunk behind a long file job.
    // -----------------------------------------------------------------------
    using sjson = nlohmann::json;
    struct live_stream {
        uint32_t sid;
        pid_t worker_pid;
        int64_t last_ms;
    };
    std::mutex streams_mutex;
    std::map<std::string, live_stream> streams;
    std::atomic<uint32_t> next_sid{1};
    auto now_ms = []() {
        return (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    // Runs one stream op on the worker or the in-process backend. Caller holds model_mutex.
    auto stream_op = [&](const sjson& meta, const float* pcm, int n) -> sjson {
        if (worker)
            return worker->stream(meta, pcm, n);
        if (!backend)
            return {{"error", "no model loaded"}};
        const std::string op = meta.value("op", std::string{});
        const uint32_t sid = meta.value("sid", 0u);
        if (op == "begin") {
            crispasr_stream_opts o;
            o.chunk_sec = meta.value("chunk_sec", o.chunk_sec);
            o.right_sec = meta.value("right_sec", o.right_sec);
            o.left_sec = meta.value("left_sec", o.left_sec);
            o.vad_threshold = meta.value("vad_threshold", o.vad_threshold);
            if (!backend->stream_begin(sid, o))
                return {{"error", std::string("backend '") + backend->name() + "' cannot stream"}};
            return sjson::object();
        }
        if (op == "end") {
            backend->stream_end(sid);
            return sjson::object();
        }
        auto d = backend->stream_feed(sid, pcm, n, meta.value("final", false), meta.value("partial", 0));
        if (!d.ok)
            return {{"error", d.error}};
        sjson words = sjson::array();
        for (const auto& w : d.words)
            words.push_back({{"word", w.text}, {"start", w.t0 / 100.0}, {"end", w.t1 / 100.0}});
        return {{"text", d.text},
                {"partial", d.partial},
                {"words", words},
                {"windows", {{"encoded", d.n_encoded}, {"skipped", d.n_skipped}, {"gated", d.gated}}},
                {"speech", stream_speech_json<sjson>(d)}};
    };
    auto current_pid = [&]() -> pid_t { return worker ? worker->pid() : 0; };
    // Streams fed within the last 120 s on the current worker; drops the rest from the table.
    auto live_stream_count = [&]() -> int {
        std::lock_guard<std::mutex> lk(streams_mutex);
        for (auto it = streams.begin(); it != streams.end();) {
            if (now_ms() - it->second.last_ms > 120000 || it->second.worker_pid != current_pid())
                it = streams.erase(it);
            else
                ++it;
        }
        return (int)streams.size();
    };

    svr.Post("/v1/stream", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        touch_last_request();
        if (!ensure_loaded(res))
            return;
        sjson body = sjson::object();
        if (!req.body.empty()) {
            try {
                body = sjson::parse(req.body);
            } catch (const std::exception&) {
                json_error(res, 400, "body must be JSON");
                return;
            }
        }
        sjson meta = {{"op", "begin"}};
        // Speech gate: skip windows FireRedVAD finds no speech in. Default from
        // PARAKEET_STREAM_VAD_THRESHOLD (0 = off); the body's vad_threshold overrides.
        static const float vad_default = []() {
            const char* e = std::getenv("PARAKEET_STREAM_VAD_THRESHOLD");
            return e && *e ? (float)std::atof(e) : 0.0f;
        }();
        meta["vad_threshold"] = vad_default;
        for (const char* k : {"chunk_sec", "right_sec", "left_sec", "vad_threshold"})
            if (body.contains(k) && body[k].is_number())
                meta[k] = body[k].get<float>();
        // Drop idle streams first.
        std::vector<uint32_t> stale;
        {
            std::lock_guard<std::mutex> lk(streams_mutex);
            for (auto it = streams.begin(); it != streams.end();) {
                if (now_ms() - it->second.last_ms > 120000) {
                    if (it->second.worker_pid == current_pid())
                        stale.push_back(it->second.sid);
                    it = streams.erase(it);
                } else {
                    ++it;
                }
            }
        }
        const uint32_t sid = next_sid.fetch_add(1);
        meta["sid"] = sid;
        sjson r;
        pid_t pid;
        {
            std::lock_guard<std::mutex> lock(model_mutex);
            for (uint32_t s : stale)
                stream_op({{"op", "end"}, {"sid", s}}, nullptr, 0);
            r = stream_op(meta, nullptr, 0);
            pid = current_pid();
        }
        if (r.contains("error")) {
            json_error(res, 400, r["error"].get<std::string>());
            return;
        }
        const std::string id = std::to_string(sid) + "-" + std::to_string(now_ms());
        {
            std::lock_guard<std::mutex> lk(streams_mutex);
            streams[id] = {sid, pid, now_ms()};
        }
        res.set_content(sjson({{"id", id}}).dump(), "application/json");
    });

    svr.Post(R"(/v1/stream/([\w-]+)/audio)", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        touch_last_request();
        const std::string id = req.matches[1];
        live_stream ls;
        {
            std::lock_guard<std::mutex> lk(streams_mutex);
            auto it = streams.find(id);
            if (it == streams.end()) {
                json_error(res, 404, "unknown stream");
                return;
            }
            it->second.last_ms = now_ms();
            ls = it->second;
        }
        if (req.body.size() % 2) {
            json_error(res, 400, "body must be s16le PCM (even byte count)");
            return;
        }
        const size_t n = req.body.size() / 2;
        std::vector<float> pcm(n);
        const auto* p = reinterpret_cast<const unsigned char*>(req.body.data());
        for (size_t i = 0; i < n; i++)
            pcm[i] = (float)(int16_t)(p[2 * i] | (p[2 * i + 1] << 8)) / 32768.0f;
        const bool final = req.get_param_value("final") == "1";
        sjson meta = {{"op", "feed"}, {"sid", ls.sid}, {"final", final}, {"partial", req.get_param_value("partial").empty() ? 0 : std::atoi(req.get_param_value("partial").c_str())}};
        sjson r;
        bool lost = false;
        {
            std::lock_guard<std::mutex> lock(model_mutex);
            lost = !model_loaded.load() || current_pid() != ls.worker_pid || (worker && !worker->is_alive());
            if (!lost)
                r = stream_op(meta, pcm.data(), (int)n);
        }
        if (lost || final || r.contains("error")) {
            std::lock_guard<std::mutex> lk(streams_mutex);
            streams.erase(id);
        }
        if (lost) {
            json_error(res, 410, "stream lost (model unloaded or worker restarted); open a new one");
            return;
        }
        if (r.contains("error")) {
            json_error(res, 500, r["error"].get<std::string>());
            return;
        }
        r["done"] = final;
        res.set_content(r.dump(), "application/json");
    });

    svr.Delete(R"(/v1/stream/([\w-]+))", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        const std::string id = req.matches[1];
        live_stream ls;
        {
            std::lock_guard<std::mutex> lk(streams_mutex);
            auto it = streams.find(id);
            if (it == streams.end()) {
                json_error(res, 404, "unknown stream");
                return;
            }
            ls = it->second;
            streams.erase(it);
        }
        {
            std::lock_guard<std::mutex> lock(model_mutex);
            if (model_loaded.load() && current_pid() == ls.worker_pid)
                stream_op({{"op", "end"}, {"sid", ls.sid}}, nullptr, 0);
        }
        res.set_content("{\"ok\":true}", "application/json");
    });

    // -----------------------------------------------------------------------
    // POST /load — hot-swap model
    // -----------------------------------------------------------------------
    svr.Post("/load", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        std::unique_lock<std::shared_mutex> jobs(file_jobs);
        std::lock_guard<std::mutex> lock(model_mutex);

        std::string new_model = form_string(req, "model");
        std::string new_backend = form_string(req, "backend");

        if (new_model.empty()) {
            json_error(res, 400, "no 'model' field");
            return;
        }

        if (new_backend.empty())
            new_backend = crispasr_detect_backend_from_gguf(new_model);

        const bool new_model_is_auto = new_model == "auto" || new_model == "default";
        if (new_backend.empty() && new_model_is_auto)
            new_backend = "whisper";
        if (new_backend.empty()) {
            json_error(res, 400, "cannot detect backend for model '" + new_model + "'");
            return;
        }

        // Snapshot prior config so we can roll back if the new backend fails.
        const std::string prior_backend_name = backend_name;
        const std::string prior_model = params.model;
        whisper_params new_params = params;
        new_params.model = new_model;
        new_params.backend = new_backend;
        std::string new_backend_name = new_backend;

        if (!resolve_model_into_params(new_params, new_backend_name)) {
            json_error(res, 500, "failed to resolve model '" + new_model + "' for backend '" + new_backend + "'");
            return;
        }

        // Commit the new params + backend_name; load_backend_locked builds the
        // new backend before dropping the prior one, so a failed init leaves
        // `backend` pointing at the still-alive previous model — we just need
        // to restore params/backend_name so /v1/models reflects reality.
        params = new_params;
        backend_name = new_backend_name;
        if (!load_backend_locked()) {
            params.model = prior_model;
            backend_name = prior_backend_name;
            json_error(res, 500, "failed to load model '" + new_params.model + "' with backend '" + new_backend + "'");
            return;
        }

        fprintf(stderr, "crispasr-server: hot-swapped to '%s' backend, model '%s'\n", backend_name.c_str(),
                params.model.c_str());
        res.set_content("{\"status\": \"ok\", \"backend\": \"" + crispasr_json_escape(backend_name) + "\"}",
                        "application/json");
    });

    // -----------------------------------------------------------------------
    // POST /unload — free model + GPU memory
    //
    // Matches kobbler/docker/parakeet-stt/server.py:/unload semantics so the
    // GPU gate (api/src/gpu_lock.rs) can ask either backend to release VRAM
    // when a higher-priority service needs it. Sets model_loaded=false; lazy
    // mode means the next inference request reloads.
    // -----------------------------------------------------------------------
    svr.Post("/unload", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        // Live streams die with the worker, so refuse unless forced. The GPU gate reads only the
        // status code: a 409 keeps STT resident while someone is mid-conversation.
        const int n_live = live_stream_count();
        if (n_live > 0 && req.get_param_value("force") != "1") {
            json_error(res, 409, std::to_string(n_live) + " live stream(s) open; POST /unload?force=1 to kill them");
            return;
        }
        std::unique_lock<std::shared_mutex> jobs(file_jobs);
        std::lock_guard<std::mutex> lock(model_mutex);
        free_backend_locked();
        res.set_content("{\"status\": \"unloaded\"}", "application/json");
    });

    // -----------------------------------------------------------------------
    // GET /health
    //
    // Shape matches what koblem's SttClient (api/src/stt.rs::HealthInfo)
    // tolerates plus extras: {status, model_loaded, backend, model}.
    // status="loading" only during the brief window between server bind and
    // initial-load completion (eager mode); lazy mode reports "ok" with
    // model_loaded=false until the first request triggers load.
    // -----------------------------------------------------------------------
    svr.Get("/health", [&](const Request&, Response& res) {
        // In worker mode, the authoritative liveness signal is the worker
        // process itself — model_loaded is a parent-side hint that gets
        // stale if the worker dies out-of-band. Probing worker->is_alive()
        // here actively reaps a dead child so /health stops lying about
        // model_loaded after a crash.
        bool loaded = model_loaded.load();
        if (worker && !worker->is_alive())
            loaded = false;
        const bool serving = ready.load() || lazy_load;
        std::ostringstream js;
        js << "{\"status\": \"" << (serving ? "ok" : "loading") << "\"";
        js << ", \"model_loaded\": " << (loaded ? "true" : "false");
        js << ", \"backend\": \"" << crispasr_json_escape(backend_name) << "\"";
        js << ", \"model\": \"" << crispasr_json_escape(params.model) << "\"";
        if (worker) {
            js << ", \"worker_isolation\": true";
            js << ", \"worker_pid\": " << (worker->is_alive() ? (int)worker->pid() : 0);
        }
        js << "}";
        if (!serving)
            res.status = 503;
        res.set_content(js.str(), "application/json");
    });

    // -----------------------------------------------------------------------
    // GET /v1/gpu/status — GPU residency announce for the koblem gate.
    // -----------------------------------------------------------------------
    svr.Get("/v1/gpu/status", [&](const Request&, Response& res) {
        bool loaded = model_loaded.load();
        if (worker && !worker->is_alive())
            loaded = false;
        // busy: a live stream or a file job is using the worker. The GPU gate treats a busy
        // resident like a held one and leaves it loaded (an idle-looking direct-API worker would
        // otherwise be reclaimed by koblem's queue planner mid-conversation).
        const bool busy = loaded && (file_jobs_active.load() > 0 || live_stream_count() > 0);
        std::ostringstream js;
        js << "{\"loaded\": " << (loaded ? "true" : "false") << ", \"busy\": " << (busy ? "true" : "false");
        if (loaded && worker && !worker->worker_gpu().empty())
            js << ", \"gpu\": \"" << crispasr_json_escape(worker->worker_gpu()) << "\"";
        else
            js << ", \"gpu\": null";
        js << "}";
        res.set_content(js.str(), "application/json");
    });

    // -----------------------------------------------------------------------
    // GET /backends
    // -----------------------------------------------------------------------
    svr.Get("/backends", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        auto names = crispasr_list_backends();
        std::ostringstream js;
        js << "{\"backends\": [";
        for (size_t i = 0; i < names.size(); i++) {
            if (i)
                js << ", ";
            js << "\"" << crispasr_json_escape(names[i]) << "\"";
        }
        js << "], \"active\": \"" << crispasr_json_escape(backend_name) << "\"}";
        res.set_content(js.str(), "application/json");
    });

    // -----------------------------------------------------------------------
    // GET /v1/models — OpenAI-compatible model list
    // -----------------------------------------------------------------------
    svr.Get("/v1/models", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        std::ostringstream js;
        js << "{\"object\": \"list\", \"data\": [{";
        js << "\"id\": \"" << crispasr_json_escape(params.model) << "\", ";
        js << "\"object\": \"model\", ";
        js << "\"owned_by\": \"crispasr\", ";
        js << "\"backend\": \"" << crispasr_json_escape(backend_name) << "\"";
        js << "}]}";
        res.set_content(js.str(), "application/json");
    });

    // -----------------------------------------------------------------------
    // POST /v1/audio/speech — OpenAI-compatible TTS endpoint
    //
    // Body: application/json
    //   {
    //     "input":           "TEXT to synthesize",       (required)
    //     "model":           "<model id>",               (optional, ignored — we serve the loaded one)
    //     "voice":           "<name in --voice-dir>",    (optional)
    //     "instructions":    "<voice direction prose>",  (optional, applied via params.tts_instruct)
    //     "speed":           0.25 .. 4.0,                (optional, default 1.0)
    //     "response_format": "wav" | "pcm" | "f32"       (optional, default "wav")
    //   }
    //
    // Returns:
    //   200 audio/wav                 — 16-bit PCM int16 RIFF, 24 kHz mono (default)
    //   200 audio/pcm                 — raw int16 LE PCM, 24 kHz mono (OpenAI spec)
    //   200 application/octet-stream  — raw float32 PCM (crispasr-specific f32)
    //
    //   400 — backend lacks CAP_TTS, missing/empty input, input too long,
    //         malformed body, unknown response_format, speed out of range
    //   500 — backend->synthesize returned empty (e.g. unknown voice)
    //   503 — model still loading
    //
    // OpenAI compatibility notes:
    //   - `model` is read but not validated — clients always send it; we
    //     serve whatever was loaded via -m or POST /load. Surfaced in
    //     the synth log line for diagnostics.
    //   - `pcm` is OpenAI's 24 kHz signed 16-bit LE mono raw byte
    //     stream (no header). `f32` is the crispasr extension that
    //     emits raw float32 for downstream DSP.
    //   - `instructions` maps to params.tts_instruct (qwen3-tts
    //     VoiceDesign). On non-VoiceDesign backends it's silently
    //     ignored — OpenAI clients don't expect it to ever 4xx.
    //   - `speed` is applied as a post-synth linear resampler. Native
    //     backend duration knobs are a future improvement.
    //
    // Voice handling: the `voice` field is passed through to
    // params.tts_voice verbatim. Each backend interprets it on its
    // own terms — qwen3-tts CustomVoice resolves it as a speaker
    // name, orpheus resolves "tara"/"leah" as presets, qwen3-tts
    // Base resolves it as a path or (with --voice-dir set) as a
    // bare name relative to the voice-dir. When "voice" is omitted
    // the request inherits whatever was set at server startup via
    // --voice / --instruct.
    // -----------------------------------------------------------------------
    svr.Post("/v1/audio/speech", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        touch_last_request();
        if (!ensure_loaded(res))
            return;
        const uint32_t active_caps = worker ? worker->capabilities() : (backend ? backend->capabilities() : 0u);
        const bool have_active = worker ? worker->is_alive() : (backend != nullptr);
        if (!have_active || !(active_caps & CAP_TTS)) {
            json_error(res, 400,
                       "loaded backend '" + backend_name +
                           "' does not support TTS (no CAP_TTS); load a TTS backend "
                           "(e.g. qwen3-tts, kokoro, vibevoice, orpheus) via POST /load");
            return;
        }

        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (...) {
            json_error(res, 400, "invalid JSON body", "invalid_json");
            return;
        }

        std::string text = body.value("input", "");
        if (text.empty()) {
            json_error(res, 400, "missing or empty 'input' field", "missing_required_field", "input");
            return;
        }
        if (params.tts_max_input_chars > 0 && (int)text.size() > params.tts_max_input_chars) {
            json_error(res, 400,
                       "'input' length " + std::to_string(text.size()) + " exceeds the configured limit of " +
                           std::to_string(params.tts_max_input_chars) +
                           " chars; raise --tts-max-input-chars or split the input client-side",
                       "input_too_long", "input");
            return;
        }

        // Read but don't validate `model` — we serve whatever was loaded.
        // Surfaced in the log line below for diagnostics.
        std::string requested_model = body.value("model", "");

        std::string voice_name = body.value("voice", "");
        std::string instructions = body.value("instructions", "");
        std::string response_format = body.value("response_format", std::string("wav"));
        if (response_format != "wav" && response_format != "pcm" && response_format != "f32") {
            json_error(res, 400, "response_format must be one of 'wav', 'pcm', or 'f32'", "unsupported_response_format",
                       "response_format");
            return;
        }

        float speed = body.value("speed", 1.0f);
        if (!(speed >= 0.25f && speed <= 4.0f)) {
            json_error(res, 400, "'speed' must be between 0.25 and 4.0 (got " + std::to_string(speed) + ")",
                       "invalid_speed", "speed");
            return;
        }

        // Per-request param overrides — copy then mutate. The voice
        // string is passed through verbatim; the backend adapter owns
        // the interpretation (speaker name, preset, path, or bare name
        // relative to --voice-dir). rp.tts_voice_dir already carries
        // the server's configured dir for adapters that want to do
        // bare-name resolution.
        //
        // `instructions` maps to params.tts_instruct (qwen3-tts
        // VoiceDesign). Non-VoiceDesign backends silently ignore it;
        // we don't 4xx because OpenAI clients always include the field
        // when they're using gpt-4o-mini-tts and shouldn't see errors
        // when pointed at a base TTS server.
        whisper_params rp = params;
        if (!voice_name.empty())
            rp.tts_voice = voice_name;
        if (!instructions.empty())
            rp.tts_instruct = instructions;

        // Long-form chunking (PLAN §75d / issue #66): split input on
        // sentence boundaries before dispatching to the backend so each
        // synth stays inside the talker's healthy training horizon.
        // Single-sentence input becomes a 1-element vector; the per-call
        // overhead is one std::vector<float> move.
        //
        // VibeVoice Base voice cloning relies on the continuous prompt +
        // generated-text context to maintain speaker identity and prosody.
        // Chunking degrades it, so keep the request as one synthesis call.
        auto t0 = std::chrono::steady_clock::now();
        const std::vector<std::string> sentences = crispasr_tts_plan_chunks_for_backend(text, backend->name());

        std::vector<std::vector<float>> chunks;
        chunks.reserve(sentences.size());
        {
            std::lock_guard<std::mutex> lock(model_mutex);
            for (const auto& sent : sentences) {
                std::vector<float> chunk = worker ? worker->synthesize(sent, rp) : backend->synthesize(sent, rp);
                if (!chunk.empty())
                    chunks.push_back(std::move(chunk));
            }
        }
        // 200 ms silence at 24 kHz between chunks. Inaudible click
        // suppression at boundaries; long enough that the listener
        // perceives a natural sentence pause without dragging.
        std::vector<float> pcm = crispasr_tts_concat_with_silence(chunks, 4800);
        auto t1 = std::chrono::steady_clock::now();

        if (pcm.empty()) {
            json_error(res, 500, "synthesis failed (backend returned empty audio)", "synthesis_failed");
            return;
        }

        // Apply speed via linear-interpolation resampler. speed=1.0 is a
        // no-op. Quality loss vs a sinc resampler is minimal at modest
        // speeds (0.5x .. 2.0x) for speech; backends that grow native
        // duration knobs will plumb through `rp.tts_speed` directly and
        // bypass this path.
        if (speed != 1.0f) {
            const int in_n = (int)pcm.size();
            const int out_n = std::max(1, (int)((float)in_n / speed));
            std::vector<float> resampled((size_t)out_n);
            for (int i = 0; i < out_n; i++) {
                const float src = (float)i * speed;
                const int s0 = (int)src;
                const int s1 = std::min(s0 + 1, in_n - 1);
                const float frac = src - (float)s0;
                resampled[i] = pcm[s0] * (1.0f - frac) + pcm[s1] * frac;
            }
            pcm = std::move(resampled);
        }

        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const double audio_s = (double)pcm.size() / 24000.0;
        fprintf(stderr,
                "crispasr-server: synthesized %.1fs audio in %.2fs (RTF=%.2f) "
                "voice='%s' speed=%.2f format=%s model='%s' chunks=%zu\n",
                audio_s, elapsed_s, elapsed_s > 0 ? elapsed_s / audio_s : 0.0,
                voice_name.empty() ? "<startup>" : voice_name.c_str(), speed, response_format.c_str(),
                requested_model.empty() ? "<unset>" : requested_model.c_str(), chunks.size());

        if (response_format == "f32") {
            std::string buf((const char*)pcm.data(), pcm.size() * sizeof(float));
            res.set_content(std::move(buf), "application/octet-stream");
        } else if (response_format == "pcm") {
            // OpenAI's pcm: 24 kHz signed 16-bit LE mono raw bytes, no
            // header. Content-Type is documented as audio/pcm; clients
            // know the rate out-of-band from the spec.
            std::string raw = crispasr_make_pcm_int16_le(pcm.data(), (int)pcm.size());
            res.set_content(std::move(raw), "audio/pcm");
        } else {
            std::string wav = crispasr_make_wav_int16(pcm.data(), (int)pcm.size(), 24000);
            res.set_content(std::move(wav), "audio/wav");
        }
    });

    // -----------------------------------------------------------------------
    // GET /v1/voices — list voices in --voice-dir (CAP_TTS only)
    // Returns: {"voices": [{"name": "<stem>", "format": "wav"|"gguf"}, ...]}
    // -----------------------------------------------------------------------
    svr.Get("/v1/voices", [&](const Request& req, Response& res) {
        if (!require_auth(req, res))
            return;
        const bool have_active = worker ? worker->is_alive() : (backend != nullptr);
        if (!model_loaded.load() || !have_active) {
            json_error(res, 503, "no model loaded");
            return;
        }
        const uint32_t active_caps = worker ? worker->capabilities() : backend->capabilities();
        if (!(active_caps & CAP_TTS)) {
            json_error(res, 400,
                       "loaded backend '" + backend_name +
                           "' does not support TTS (no CAP_TTS); load a TTS backend "
                           "(e.g. qwen3-tts, kokoro, vibevoice, orpheus) via POST /load");
            return;
        }

        std::ostringstream js;
        js << "{\"voices\": [";
        bool first = true;
        if (!params.tts_voice_dir.empty()) {
            std::error_code ec;
            for (const auto& entry : std::filesystem::directory_iterator(params.tts_voice_dir, ec)) {
                if (ec)
                    break;
                if (!entry.is_regular_file())
                    continue;
                const auto& path = entry.path();
                const std::string ext = path.extension().string();
                if (ext != ".wav" && ext != ".gguf")
                    continue;
                const std::string stem = path.stem().string();
                const char* fmt = (ext == ".wav") ? "wav" : "gguf";
                if (!first)
                    js << ", ";
                js << "{\"name\": \"" << crispasr_json_escape(stem) << "\", \"format\": \"" << fmt << "\"}";
                first = false;
            }
        }
        js << "]}";
        res.set_content(js.str(), "application/json");
    });

    // -----------------------------------------------------------------------
    // Catch unmatched routes. cpp-httplib invokes the error handler for any
    // 4xx/5xx response, including ones our own route handlers produced via
    // json_error() — so guard on `res.body.empty()` to avoid clobbering the
    // structured error bodies the route handlers already set. Empty body
    // here means no route matched (or a matched route forgot to call
    // set_content), so falling back to the legacy "not found" payload is
    // safe.
    svr.set_error_handler([&](const Request& req, Response& res) {
        if (!res.body.empty())
            return;
        fprintf(stderr, "crispasr-server: %s %s → %d (no matching route)\n", req.method.c_str(), req.path.c_str(),
                res.status);
        res.set_content("{\"error\": \"not found. Use POST /v1/audio/transcriptions\"}", "application/json");
    });

    // Start
    // -----------------------------------------------------------------------
    // backend (or worker) may be null in lazy mode; gate the TTS-banner on
    // whether we actually have a loaded backend, otherwise just suppress
    // the TTS lines until the first /load (which can swap to a TTS backend
    // at runtime).
    const uint32_t boot_caps = worker ? worker->capabilities() : (backend ? backend->capabilities() : 0u);
    const bool tts = (boot_caps & CAP_TTS) != 0;
    fprintf(stderr, "\ncrispasr-server: listening on %s:%d\n", host.c_str(), port);
    fprintf(stderr, "  POST /inference                  — upload audio (native JSON)\n");
    fprintf(stderr, "  POST /v1/audio/transcriptions    — OpenAI-compatible API\n");
    if (tts) {
        fprintf(stderr, "  POST /v1/audio/speech            — TTS (OpenAI-compatible)\n");
    }
    fprintf(stderr, "  POST /load                       — hot-swap model\n");
    fprintf(stderr, "  POST /unload                     — free model + GPU memory\n");
    fprintf(stderr, "  GET  /health                     — server status\n");
    fprintf(stderr, "  GET  /backends                   — list backends\n");
    fprintf(stderr, "  GET  /v1/models                  — model info\n");
    if (tts) {
        fprintf(stderr, "  GET  /v1/voices                  — list voices in --voice-dir\n");
        if (params.tts_voice_dir.empty()) {
            fprintf(stderr, "crispasr-server: warning: --voice-dir not set; /v1/voices will return empty "
                            "and /v1/audio/speech will reject requests with a 'voice' field\n");
        }
    }
    fprintf(stderr, "\n");
    if (!api_keys.empty())
        fprintf(stderr, "crispasr-server: API key authentication enabled\n");
    if (worker)
        fprintf(stderr, "crispasr-server: worker-isolation enabled (subprocess holds GPU; /unload SIGKILLs it)\n");
    if (lazy_load)
        fprintf(stderr, "crispasr-server: lazy-load enabled (model loads on first request)\n");
    if (idle_unload_seconds > 0)
        fprintf(stderr, "crispasr-server: idle-unload after %ds of inactivity\n", idle_unload_seconds);

    // Idle-unload watchdog. Wakes once a second; when the model is loaded
    // and last_request_ms is older than the threshold, frees the backend.
    // Stops cleanly via watchdog_stop on listen() return — we'd rather have
    // a tidy join() on shutdown than detach() and race container teardown.
    std::atomic<bool> watchdog_stop{false};
    std::condition_variable watchdog_cv;
    std::mutex watchdog_cv_mutex;
    std::thread watchdog;
    if (idle_unload_seconds > 0) {
        watchdog = std::thread([&]() {
            for (;;) {
                std::unique_lock<std::mutex> lk(watchdog_cv_mutex);
                if (watchdog_cv.wait_for(lk, std::chrono::seconds(1), [&]() { return watchdog_stop.load(); }))
                    return;
                lk.unlock();
                if (!model_loaded.load())
                    continue;
                const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                           std::chrono::steady_clock::now().time_since_epoch())
                                           .count();
                const int64_t last = last_request_ms.load();
                if (last == 0)
                    continue; // never received a request — leave loaded
                if ((now_ms - last) >= (int64_t)idle_unload_seconds * 1000) {
                    fprintf(stderr, "crispasr-server: idle %ds since last request — unloading\n", idle_unload_seconds);
                    std::unique_lock<std::shared_mutex> jobs(file_jobs);
                    std::lock_guard<std::mutex> lock(model_mutex);
                    free_backend_locked();
                }
            }
        });
    }

    svr.listen(host, port);

    if (watchdog.joinable()) {
        {
            std::lock_guard<std::mutex> lk(watchdog_cv_mutex);
            watchdog_stop.store(true);
        }
        watchdog_cv.notify_all();
        watchdog.join();
    }
    return 0;
}
