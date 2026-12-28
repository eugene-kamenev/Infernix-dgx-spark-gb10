// The tool-call reasoning store (serve/reasoning_store.h, --restore-tool-reasoning, candidates DR-02): an
// assistant tool-call turn sent back without reasoning takes its response's reasoning; a turn that has
// reasoning, an unknown id, or ids of two responses is left as it is; the oldest responses go first by count
// and by bytes.

#include "serve/http_server.h"
#include "serve/reasoning_store.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>
#include <spdlog/sinks/null_sink.h>

#include <chrono>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using infernix::ChatRole;
using infernix::serve::ChatTurn;
using infernix::serve::GenerationBackend;
using infernix::serve::GenerationConsumerMode;
using infernix::serve::GenerationOutcome;
using infernix::serve::GenerationRequest;
using infernix::serve::HttpServer;
using infernix::serve::PreparedRequest;
using infernix::serve::ReasoningStore;
using infernix::serve::ServeOptions;
using infernix::serve::StreamSink;
using infernix::serve::ToolCall;
using Json = nlohmann::json;

namespace {

int failures = 0;

void check(bool pass, const char* message) {
    if (!pass) {
        std::cerr << "FAIL " << message << '\n';
        ++failures;
    }
}

ChatTurn assistant(std::vector<std::string> ids, std::string reasoning = {}) {
    ChatTurn turn;
    turn.role = ChatRole::Assistant;
    for (std::string& id : ids) { turn.tool_calls.push_back(ToolCall{.id = std::move(id), .name = "read", .arguments_json = "{}"}); }
    turn.reasoning_content = std::move(reasoning);
    return turn;
}

ChatTurn user() {
    ChatTurn turn;
    turn.role = ChatRole::User;
    return turn;
}

} // namespace

int main() {
    {
        ReasoningStore store(16, 1 << 20);
        store.remember(std::vector<std::string>{"call_a", "call_b"}, "think one");
        store.remember(std::vector<std::string>{"call_c"}, "think two");
        store.remember(std::vector<std::string>{"call_d"}, ""); // nothing to restore
        std::vector<ChatTurn> turns{user(),
                                    assistant({"call_a", "call_b"}),
                                    assistant({"call_c"}, "the client's own"),
                                    assistant({"call_a", "call_c"}),
                                    assistant({"call_x"}),
                                    assistant({"call_d"}),
                                    assistant({"call_c"})};
        const auto result = store.restore(turns);
        check(result.missing == 5, "five tool-call turns came without reasoning");
        check(result.restored == 2, "two of them are one remembered response's");
        check(turns[1].reasoning_content == "think one", "a response's calls take its reasoning");
        check(turns[2].reasoning_content == "the client's own", "reasoning the client sent is kept");
        check(turns[3].reasoning_content.empty(), "calls of two responses take neither");
        check(turns[4].reasoning_content.empty(), "an unknown call id takes nothing");
        check(turns[5].reasoning_content.empty(), "a response without reasoning is not remembered");
        check(turns[6].reasoning_content == "think two", "a later turn of the same id takes it again");
        check(infernix::serve::count_missing_reasoning(turns) == 3, "the count alone sees the turns still without reasoning");
    }
    {
        // Count bound: the oldest response goes when a third arrives.
        ReasoningStore store(2, 1 << 20);
        store.remember(std::vector<std::string>{"a"}, "one");
        store.remember(std::vector<std::string>{"b"}, "two");
        store.remember(std::vector<std::string>{"c"}, "three");
        std::vector<ChatTurn> turns{assistant({"a"}), assistant({"b"}), assistant({"c"})};
        const auto result = store.restore(turns);
        check(store.responses() == 2, "two responses are kept");
        check(result.restored == 2 && turns[0].reasoning_content.empty() && turns[1].reasoning_content == "two" &&
                  turns[2].reasoning_content == "three",
              "the count bound evicts the oldest response");
    }
    {
        // Byte bound: 10 bytes hold two 4-byte reasonings, not a third; a reasoning past the bound is not kept.
        ReasoningStore store(16, 10);
        store.remember(std::vector<std::string>{"a"}, "aaaa");
        store.remember(std::vector<std::string>{"b"}, "bbbb");
        store.remember(std::vector<std::string>{"c"}, "cccc");
        store.remember(std::vector<std::string>{"d"}, "dddddddddddd");
        std::vector<ChatTurn> turns{assistant({"a"}), assistant({"b"}), assistant({"c"}), assistant({"d"})};
        store.restore(turns);
        check(turns[0].reasoning_content.empty() && turns[1].reasoning_content == "bbbb" &&
                  turns[2].reasoning_content == "cccc" && turns[3].reasoning_content.empty(),
              "the byte bound evicts the oldest response and refuses one larger than the store");
    }
    {
        // An id reused by a later response names the later one; evicting the earlier keeps it.
        ReasoningStore store(2, 1 << 20);
        store.remember(std::vector<std::string>{"a"}, "first");
        store.remember(std::vector<std::string>{"a"}, "second");
        store.remember(std::vector<std::string>{"b"}, "third");
        std::vector<ChatTurn> turns{assistant({"a"})};
        store.restore(turns);
        check(turns[0].reasoning_content == "second", "a reused id survives the eviction of its earlier response");
    }

    // End-to-end /v1/responses HTTP tests: aggregate, streaming, /v1/responses/input_tokens,
    // stored previous_response_id continuations, wire input_items invariance, and metrics.
    {
        class RecordingBackend final : public GenerationBackend {
        public:
            RecordingBackend() {
                engine_options_.context_cache.hybrid.device_snapshot_slots = 1;
            }

            void enqueue(GenerationOutcome next) {
                std::lock_guard lock(mutex_);
                planned_.push_back(std::move(next));
            }

            GenerationRequest last_prepared() const {
                std::lock_guard lock(mutex_);
                return last_request_;
            }

            const infernix::EngineOptions& engine_options() const override { return engine_options_; }
            infernix::LoadSummary load_summary() const override {
                infernix::LoadSummary summary;
                summary.model_name = "test-model";
                return summary;
            }
            infernix::ModelMetadata model_metadata() const override { return {}; }
            infernix::MemorySummary memory_summary() const override { return {}; }
            infernix::RuntimeStats runtime_stats() const override { return {}; }
            void reset_execution_maxima() noexcept override {}
            bool is_available() const override { return true; }
            bool has_failed() const override { return false; }
            infernix::ModelSamplingDefaults sampling_defaults() const override { return {}; }
            std::vector<infernix::TokenId> tokenize_text(std::string_view) const override { return {}; }

            PreparedRequest prepare(const GenerationRequest& request, GenerationConsumerMode,
                                    infernix::GenerationObservationOptions,
                                    std::function<bool()>) const override {
                std::lock_guard lock(mutex_);
                last_request_ = request;
                PreparedRequest prepared;
                prepared.prompt_tokens = count_tokens_locked(request);
                return prepared;
            }

            PreparedRequest prepare_continuation(const GenerationRequest& request,
                                                 GenerationConsumerMode mode,
                                                 infernix::GenerationObservationOptions observation,
                                                 std::function<bool()> cancel) const override {
                return prepare(request, mode, observation, std::move(cancel));
            }

            int count_prompt_tokens(const GenerationRequest& request,
                                    std::function<bool()>) const override {
                std::lock_guard lock(mutex_);
                return count_tokens_locked(request);
            }

            GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                                  std::function<bool()>) override {
                GenerationOutcome out;
                {
                    std::lock_guard lock(mutex_);
                    if (planned_.empty()) { throw std::logic_error("no planned outcome"); }
                    out = std::move(planned_.front());
                    planned_.pop_front();
                }
                out.prompt_tokens = prepared.prompt_tokens;
                if (sink != nullptr) {
                    if (!out.reasoning.empty() && sink->on_reasoning) {
                        sink->on_reasoning(out.reasoning);
                    }
                    if (!out.text.empty() && sink->on_content) { sink->on_content(out.text); }
                    for (std::size_t i = 0; i < out.tool_calls.size(); ++i) {
                        if (sink->on_tool_call) {
                            sink->on_tool_call(infernix::ToolCallDelta{
                                .index     = static_cast<std::uint32_t>(i),
                                .name      = out.tool_calls[i].name,
                                .arguments = out.tool_calls[i].arguments_json,
                                .complete  = true,
                            });
                        }
                    }
                }
                return out;
            }

            void admit(PreparedRequest&, std::function<bool()>) const override {}
            void stop() noexcept override {}

        private:
            static int count_tokens_locked(const GenerationRequest& request) {
                int total = request.tools.empty() ? 10 : 20;
                for (const ChatTurn& turn : request.messages) {
                    total += 4 + static_cast<int>(turn.reasoning_content.size());
                }
                return total;
            }

            infernix::EngineOptions engine_options_;
            mutable std::mutex mutex_;
            mutable GenerationRequest last_request_;
            std::deque<GenerationOutcome> planned_;
        };

        const auto free_port = [] {
            httplib::Server probe;
            const int port = probe.bind_to_any_port("127.0.0.1");
            probe.stop();
            return port;
        };

        const Json read_tool = Json{
            {"type", "function"},
            {"name", "read"},
            {"description", "read virtual file"},
            {"parameters",
             Json{{"type", "object"},
                  {"properties", Json{{"file_path", Json{{"type", "string"}}}}},
                  {"required", Json::array({"file_path"})},
                  {"additionalProperties", false}}}};

        // 1. Server with --restore-tool-reasoning enabled.
        {
            RecordingBackend backend;
            ServeOptions options;
            options.host                   = "127.0.0.1";
            options.port                   = free_port();
            options.restore_tool_reasoning = true;
            options.log_stats_interval_ms  = 0;
            options.log_stats_panel        = false;
            auto logger = std::make_shared<spdlog::logger>(
                "reasoning-store-on", std::make_shared<spdlog::sinks::null_sink_mt>());
            HttpServer server(options, std::move(logger));
            check(options.port > 0 && server.bind(), "bound loopback server (restore on)");
            server.attach(backend);
            std::thread listener([&server] { (void)server.listen(); });
            httplib::Client client("127.0.0.1", options.port);
            client.set_connection_timeout(std::chrono::seconds(15));
            client.set_read_timeout(std::chrono::seconds(15));

            // Turn 1 (aggregate, store:false): emits reasoning + one function_call.
            GenerationOutcome turn1;
            turn1.reasoning         = "aggregate reasoning trace";
            turn1.tool_calls        = {infernix::GeneratedToolCall{.name           = "read",
                                                                   .arguments_json = R"({"file_path":"a.md"})"}};
            turn1.completion_tokens = 12;
            turn1.reasoning_tokens  = 7;
            turn1.finish_reason     = infernix::FinishReason::StopToken;
            backend.enqueue(turn1);

            const httplib::Result r1 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"tools", Json::array({read_tool})},
                     {"input", Json::array({Json{{"role", "user"}, {"content", "inspect a.md"}}})}}
                    .dump(),
                "application/json");
            check(r1 && r1->status == 200, "aggregate /v1/responses turn 1 returned 200");
            const Json b1 = r1 ? Json::parse(r1->body) : Json::object();
            std::string call1_id;
            for (const Json& item : b1.value("output", Json::array())) {
                if (item.value("type", "") == "function_call") {
                    call1_id = item.value("call_id", "");
                }
            }
            check(!call1_id.empty(), "aggregate /v1/responses turn 1 emitted call_id");

            // Turn 2: client strips the reasoning Item when replaying function_call + output.
            const Json stripped_input = Json::array(
                {Json{{"role", "user"}, {"content", "inspect a.md"}},
                 Json{{"type", "function_call"},
                      {"call_id", call1_id},
                      {"name", "read"},
                      {"arguments", R"({"file_path":"a.md"})"}},
                 Json{{"type", "function_call_output"},
                      {"call_id", call1_id},
                      {"output", "1: ok"}}});

            // /v1/responses/input_tokens must count the restored reasoning without touching metrics.
            const httplib::Result count_res = client.Post(
                "/v1/responses/input_tokens",
                Json{{"model", "test-model"},
                     {"tools", Json::array({read_tool})},
                     {"input", stripped_input}}
                    .dump(),
                "application/json");
            check(count_res && count_res->status == 200, "/v1/responses/input_tokens returned 200");
            const int counted_tokens =
                count_res ? Json::parse(count_res->body).value("input_tokens", 0) : 0;

            const httplib::Result m_before = client.Get("/metrics");
            check(m_before && m_before->status == 200 &&
                      m_before->body.find("infernix_chat_reasoning_missing_total 0\n") !=
                          std::string::npos &&
                      m_before->body.find("infernix_chat_reasoning_restored_total 0\n") !=
                          std::string::npos,
                  "input_tokens must not increment reasoning restore counters");

            // Turn 2 (stream:true, store:false): restores turn 1's reasoning and emits a new call.
            GenerationOutcome turn2;
            turn2.reasoning         = "streamed reasoning trace";
            turn2.tool_calls        = {infernix::GeneratedToolCall{.name           = "read",
                                                                   .arguments_json = R"({"file_path":"b.md"})"}};
            turn2.completion_tokens = 14;
            turn2.reasoning_tokens  = 8;
            turn2.finish_reason     = infernix::FinishReason::StopToken;
            backend.enqueue(turn2);

            const httplib::Result r2 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"stream", true},
                     {"tools", Json::array({read_tool})},
                     {"input", stripped_input}}
                    .dump(),
                "application/json");
            check(r2 && r2->status == 200, "streaming /v1/responses turn 2 returned 200");
            const GenerationRequest prepared2 = backend.last_prepared();
            check(prepared2.messages.size() == 3 &&
                      prepared2.messages[1].role == ChatRole::Assistant &&
                      prepared2.messages[1].reasoning_content == "aggregate reasoning trace",
                  "aggregate /v1/responses reasoning restored onto stripped replay turn");

            // Extract streamed call_id and verify usage.input_tokens matches /input_tokens.
            std::string call2_id;
            int turn2_input_tokens = -1;
            if (r2) {
                for (std::size_t pos = 0; pos < r2->body.size();) {
                    const std::size_t end = r2->body.find("\n\n", pos);
                    if (end == std::string::npos) { break; }
                    const std::string frame = r2->body.substr(pos, end - pos);
                    const std::size_t data  = frame.find("\ndata: ");
                    if (data != std::string::npos) {
                        const Json ev = Json::parse(frame.substr(data + 7));
                        if (ev.value("type", "") == "response.completed") {
                            const Json& resp   = ev.at("response");
                            turn2_input_tokens = resp.at("usage").value("input_tokens", -1);
                            for (const Json& item : resp.value("output", Json::array())) {
                                if (item.value("type", "") == "function_call") {
                                    call2_id = item.value("call_id", "");
                                }
                            }
                        }
                    }
                    pos = end + 2;
                }
            }
            check(turn2_input_tokens == counted_tokens,
                  "/v1/responses/input_tokens matches restored /v1/responses input_tokens");
            check(!call2_id.empty(), "streaming /v1/responses turn 2 emitted call_id");

            // Turn 3 (store:true): replays streamed call without reasoning; verifies stored
            // continuation context keeps restored reasoning while input_items stays as sent.
            GenerationOutcome turn3;
            turn3.text              = "all done";
            turn3.completion_tokens = 3;
            turn3.finish_reason     = infernix::FinishReason::StopToken;
            backend.enqueue(turn3);

            const Json stripped_stream_input = Json::array(
                {Json{{"role", "user"}, {"content", "inspect b.md"}},
                 Json{{"type", "function_call"},
                      {"call_id", call2_id},
                      {"name", "read"},
                      {"arguments", R"({"file_path":"b.md"})"}},
                 Json{{"type", "function_call_output"},
                      {"call_id", call2_id},
                      {"output", "1: ok"}}});
            const httplib::Result r3 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", true},
                     {"tools", Json::array({read_tool})},
                     {"input", stripped_stream_input}}
                    .dump(),
                "application/json");
            check(r3 && r3->status == 200, "stored /v1/responses turn 3 returned 200");
            const GenerationRequest prepared3 = backend.last_prepared();
            check(prepared3.messages.size() == 3 &&
                      prepared3.messages[1].reasoning_content == "streamed reasoning trace",
                  "streamed /v1/responses reasoning restored onto stripped replay turn");
            const std::string resp3_id = r3 ? Json::parse(r3->body).value("id", "") : "";
            check(!resp3_id.empty(), "stored response returned id");

            const httplib::Result items_res =
                client.Get(("/v1/responses/" + resp3_id + "/input_items").c_str());
            check(items_res && items_res->status == 200 &&
                      Json::parse(items_res->body).at("data").size() == 3,
                  "GET /v1/responses/{id}/input_items preserves wire items without synthetic reasoning");

            // Turn 4: chain via previous_response_id -> parent context already holds restored reasoning.
            GenerationOutcome turn4;
            turn4.text              = "follow-up answer";
            turn4.completion_tokens = 3;
            turn4.finish_reason     = infernix::FinishReason::StopToken;
            backend.enqueue(turn4);

            const httplib::Result r4 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"previous_response_id", resp3_id},
                     {"tools", Json::array({read_tool})},
                     {"input", "follow up"}}
                    .dump(),
                "application/json");
            check(r4 && r4->status == 200, "chained /v1/responses turn 4 returned 200");
            const GenerationRequest prepared4 = backend.last_prepared();
            check(prepared4.messages.size() == 5 &&
                      prepared4.messages[1].reasoning_content == "streamed reasoning trace",
                  "previous_response_id continuation keeps restored reasoning in stored context");

            const httplib::Result m_after = client.Get("/metrics");
            check(m_after && m_after->status == 200 &&
                      m_after->body.find("infernix_chat_reasoning_missing_total 2\n") !=
                          std::string::npos &&
                      m_after->body.find("infernix_chat_reasoning_restored_total 2\n") !=
                          std::string::npos,
                  "/metrics reports exact missing and restored counts across /v1/responses");

            server.stop();
            listener.join();
        }

        // 2. Server with --restore-tool-reasoning off (default): counts missing, restores nothing.
        {
            RecordingBackend backend;
            ServeOptions options;
            options.host                  = "127.0.0.1";
            options.port                  = free_port();
            options.log_stats_interval_ms = 0;
            options.log_stats_panel       = false;
            auto logger = std::make_shared<spdlog::logger>(
                "reasoning-store-off", std::make_shared<spdlog::sinks::null_sink_mt>());
            HttpServer server(options, std::move(logger));
            check(options.port > 0 && server.bind(), "bound loopback server (restore off)");
            server.attach(backend);
            std::thread listener([&server] { (void)server.listen(); });
            httplib::Client client("127.0.0.1", options.port);

            GenerationOutcome turn1;
            turn1.reasoning     = "unremembered reasoning";
            turn1.tool_calls    = {infernix::GeneratedToolCall{.name           = "read",
                                                               .arguments_json = R"({"file_path":"a.md"})"}};
            turn1.finish_reason = infernix::FinishReason::StopToken;
            backend.enqueue(turn1);

            const httplib::Result r1 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"tools", Json::array({read_tool})},
                     {"input", "inspect a.md"}}
                    .dump(),
                "application/json");
            std::string call_id;
            if (r1 && r1->status == 200) {
                for (const Json& item : Json::parse(r1->body).value("output", Json::array())) {
                    if (item.value("type", "") == "function_call") {
                        call_id = item.value("call_id", "");
                    }
                }
            }

            GenerationOutcome turn2;
            turn2.text          = "done";
            turn2.finish_reason = infernix::FinishReason::StopToken;
            backend.enqueue(turn2);

            const httplib::Result r2 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"tools", Json::array({read_tool})},
                     {"input",
                      Json::array({Json{{"role", "user"}, {"content", "inspect a.md"}},
                                   Json{{"type", "function_call"},
                                        {"call_id", call_id},
                                        {"name", "read"},
                                        {"arguments", R"({"file_path":"a.md"})"}},
                                   Json{{"type", "function_call_output"},
                                        {"call_id", call_id},
                                        {"output", "1: ok"}}})}}
                    .dump(),
                "application/json");
            check(r2 && r2->status == 200 &&
                      backend.last_prepared().messages[1].reasoning_content.empty(),
                  "without --restore-tool-reasoning, /v1/responses leaves stripped reasoning empty");

            const httplib::Result metrics = client.Get("/metrics");
            check(metrics && metrics->status == 200 &&
                      metrics->body.find("infernix_chat_reasoning_missing_total 1\n") !=
                          std::string::npos &&
                      metrics->body.find("infernix_chat_reasoning_restored_total 0\n") !=
                          std::string::npos,
                  "without --restore-tool-reasoning, /v1/responses counts missing without restoring");

            server.stop();
            listener.join();
        }

        // 3. Loop-detected turns are skipped by ReasoningStore on both /v1/chat/completions and
        //    multi-round /v1/responses (filtered per round so a looped round neither poisons
        //    ReasoningStore nor discards a clean sibling round).
        {
            RecordingBackend backend;
            ServeOptions options;
            options.host                   = "127.0.0.1";
            options.port                   = free_port();
            options.restore_tool_reasoning = true;
            options.log_stats_interval_ms  = 0;
            options.log_stats_panel        = false;
            auto logger = std::make_shared<spdlog::logger>(
                "reasoning-store-loop-skip", std::make_shared<spdlog::sinks::null_sink_mt>());
            HttpServer server(options, std::move(logger));
            check(options.port > 0 && server.bind(), "bound loopback server (loop skip)");
            server.attach(backend);
            std::thread listener([&server] { (void)server.listen(); });
            httplib::Client client("127.0.0.1", options.port);

            // 3a. /v1/chat/completions: looped turn must not be remembered.
            GenerationOutcome looped_chat;
            looped_chat.reasoning              = "stuck in a loop";
            looped_chat.thinking.loop_detected = true;
            looped_chat.tool_calls             = {infernix::GeneratedToolCall{
                            .name = "read", .arguments_json = R"({"file_path":"loop.md"})"}};
            looped_chat.finish_reason          = infernix::FinishReason::StopToken;
            backend.enqueue(looped_chat);

            const Json chat_tool{{"type", "function"},
                                 {"function",
                                  {{"name", "read"},
                                   {"parameters",
                                    {{"type", "object"},
                                     {"properties", {{"file_path", {{"type", "string"}}}}},
                                     {"required", Json::array({"file_path"})}}}}}};
            const httplib::Result c1 = client.Post(
                "/v1/chat/completions",
                Json{{"model", "test-model"},
                     {"tools", Json::array({chat_tool})},
                     {"messages", Json::array({Json{{"role", "user"}, {"content", "check loop.md"}}})}}
                    .dump(),
                "application/json");
            std::string chat_call_id;
            if (c1 && c1->status == 200) {
                const Json body = Json::parse(c1->body);
                chat_call_id    = body.at("choices").at(0).at("message").at("tool_calls").at(0).at("id");
            }
            check(!chat_call_id.empty(), "looped /v1/chat/completions returned tool call id");

            GenerationOutcome chat_follow;
            chat_follow.text          = "ok";
            chat_follow.finish_reason = infernix::FinishReason::StopToken;
            backend.enqueue(chat_follow);
            const httplib::Result c2 = client.Post(
                "/v1/chat/completions",
                Json{{"model", "test-model"},
                     {"tools", Json::array({chat_tool})},
                     {"messages",
                      Json::array({Json{{"role", "user"}, {"content", "check loop.md"}},
                                   Json{{"role", "assistant"},
                                        {"tool_calls",
                                         Json::array({Json{{"id", chat_call_id},
                                                           {"type", "function"},
                                                           {"function",
                                                            {{"name", "read"},
                                                             {"arguments", R"({"file_path":"loop.md"})"}}}}})}},
                                   Json{{"role", "tool"}, {"tool_call_id", chat_call_id}, {"content", "ok"}}})}}
                    .dump(),
                "application/json");
            check(c2 && c2->status == 200 &&
                      backend.last_prepared().messages.size() == 3 &&
                      backend.last_prepared().messages[1].reasoning_content.empty(),
                  "looped /v1/chat/completions reasoning must not be restored on replay");

            // 3b. Multi-round /v1/responses (hosted tool_search round 1 + client tool call round 2):
            //     round 1 loops, round 2 is clean -> round 1 skipped, round 2 remembered.
            const Json deferred_read{{"type", "function"},
                                     {"name", "read"},
                                     {"description", "Read a file."},
                                     {"defer_loading", true},
                                     {"parameters",
                                      {{"type", "object"},
                                       {"properties", {{"file_path", {{"type", "string"}}}}},
                                       {"required", Json::array({"file_path"})}}}};
            const Json search_tool{{"type", "tool_search"}};

            GenerationOutcome r1_looped;
            r1_looped.reasoning              = "round1 looped search reasoning";
            r1_looped.thinking.loop_detected = true;
            r1_looped.tool_calls             = {infernix::GeneratedToolCall{
                            .name = "tool_search", .arguments_json = R"({"paths":["read"]})"}};
            r1_looped.finish_reason          = infernix::FinishReason::StopToken;
            GenerationOutcome r2_clean;
            r2_clean.reasoning               = "round2 clean read reasoning";
            r2_clean.thinking.loop_detected  = false;
            r2_clean.tool_calls              = {infernix::GeneratedToolCall{
                             .name = "read", .arguments_json = R"({"file_path":"clean.md"})"}};
            r2_clean.finish_reason           = infernix::FinishReason::StopToken;
            backend.enqueue(r1_looped);
            backend.enqueue(r2_clean);

            const httplib::Result mr1 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"tools", Json::array({search_tool, deferred_read})},
                     {"input", "find and read clean.md"}}
                    .dump(),
                "application/json");
            std::string search_call_id;
            std::string clean_call_id;
            if (mr1 && mr1->status == 200) {
                for (const Json& item : Json::parse(mr1->body).value("output", Json::array())) {
                    if (item.value("type", "") == "tool_search_call") {
                        search_call_id = item.value("id", "");
                    } else if (item.value("type", "") == "function_call") {
                        clean_call_id = item.value("call_id", "");
                    }
                }
            }
            check(!search_call_id.empty() && !clean_call_id.empty(),
                  "multi-round /v1/responses returned both search_call_id and clean_call_id");

            // Replay both calls stripped: round 1 (looped) must stay empty; round 2 (clean) must restore.
            GenerationOutcome mr_follow;
            mr_follow.text          = "verified";
            mr_follow.finish_reason = infernix::FinishReason::StopToken;
            backend.enqueue(mr_follow);
            const httplib::Result mr2 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"tools", Json::array({read_tool})},
                     {"input",
                      Json::array({Json{{"role", "user"}, {"content", "find and read clean.md"}},
                                   Json{{"type", "function_call"},
                                        {"call_id", search_call_id},
                                        {"name", "read"},
                                        {"arguments", R"({"file_path":"x.md"})"}},
                                   Json{{"type", "function_call_output"},
                                        {"call_id", search_call_id},
                                        {"output", "ok"}},
                                   Json{{"type", "function_call"},
                                        {"call_id", clean_call_id},
                                        {"name", "read"},
                                        {"arguments", R"({"file_path":"clean.md"})"}},
                                   Json{{"type", "function_call_output"},
                                        {"call_id", clean_call_id},
                                        {"output", "ok"}}})}}
                    .dump(),
                "application/json");
            const GenerationRequest mr_prep = backend.last_prepared();
            check(mr2 && mr2->status == 200 && mr_prep.messages.size() == 5 &&
                      mr_prep.messages[1].reasoning_content.empty() &&
                      mr_prep.messages[3].reasoning_content == "round2 clean read reasoning",
                  "multi-round /v1/responses skips looped round 1 while remembering clean round 2");

            // 3c. Reverse case (streaming): round 1 clean, round 2 looped -> round 1 remembered, round 2 skipped.
            GenerationOutcome r1_clean;
            r1_clean.reasoning              = "round1 clean search reasoning";
            r1_clean.thinking.loop_detected = false;
            r1_clean.tool_calls             = {infernix::GeneratedToolCall{
                            .name = "tool_search", .arguments_json = R"({"paths":["read"]})"}};
            r1_clean.finish_reason          = infernix::FinishReason::StopToken;
            GenerationOutcome r2_looped;
            r2_looped.reasoning              = "round2 looped read reasoning";
            r2_looped.thinking.loop_detected = true;
            r2_looped.tool_calls             = {infernix::GeneratedToolCall{
                            .name = "read", .arguments_json = R"({"file_path":"loop2.md"})"}};
            r2_looped.finish_reason          = infernix::FinishReason::StopToken;
            backend.enqueue(r1_clean);
            backend.enqueue(r2_looped);

            const httplib::Result ms1 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"stream", true},
                     {"tools", Json::array({search_tool, deferred_read})},
                     {"input", "find and read loop2.md"}}
                    .dump(),
                "application/json");
            std::string search2_call_id;
            std::string looped2_call_id;
            if (ms1 && ms1->status == 200) {
                std::size_t pos = 0;
                while (pos < ms1->body.size()) {
                    const std::size_t nl = ms1->body.find('\n', pos);
                    const std::string line =
                        ms1->body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
                    pos = nl == std::string::npos ? ms1->body.size() : nl + 1;
                    if (line.rfind("data: ", 0) == 0) {
                        const Json ev = Json::parse(line.substr(6));
                        if (ev.value("type", "") == "response.completed") {
                            for (const Json& item : ev.at("response").value("output", Json::array())) {
                                if (item.value("type", "") == "tool_search_call") {
                                    search2_call_id = item.value("id", "");
                                } else if (item.value("type", "") == "function_call") {
                                    looped2_call_id = item.value("call_id", "");
                                }
                            }
                        }
                    }
                }
            }
            check(!search2_call_id.empty() && !looped2_call_id.empty(),
                  "streamed multi-round /v1/responses returned both call ids");

            GenerationOutcome ms_follow;
            ms_follow.text          = "verified2";
            ms_follow.finish_reason = infernix::FinishReason::StopToken;
            backend.enqueue(ms_follow);
            const httplib::Result ms2 = client.Post(
                "/v1/responses",
                Json{{"model", "test-model"},
                     {"store", false},
                     {"tools", Json::array({read_tool})},
                     {"input",
                      Json::array({Json{{"role", "user"}, {"content", "find and read loop2.md"}},
                                   Json{{"type", "function_call"},
                                        {"call_id", search2_call_id},
                                        {"name", "read"},
                                        {"arguments", R"({"file_path":"x.md"})"}},
                                   Json{{"type", "function_call_output"},
                                        {"call_id", search2_call_id},
                                        {"output", "ok"}},
                                   Json{{"type", "function_call"},
                                        {"call_id", looped2_call_id},
                                        {"name", "read"},
                                        {"arguments", R"({"file_path":"loop2.md"})"}},
                                   Json{{"type", "function_call_output"},
                                        {"call_id", looped2_call_id},
                                        {"output", "ok"}}})}}
                    .dump(),
                "application/json");
            const GenerationRequest ms_prep = backend.last_prepared();
            check(ms2 && ms2->status == 200 && ms_prep.messages.size() == 5 &&
                      ms_prep.messages[1].reasoning_content == "round1 clean search reasoning" &&
                      ms_prep.messages[3].reasoning_content.empty(),
                  "streamed multi-round /v1/responses remembers clean round 1 while skipping looped round 2");

            server.stop();
            listener.join();
        }
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " reasoning_store (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
