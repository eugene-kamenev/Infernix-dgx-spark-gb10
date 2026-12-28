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
                    if (sink->on_start) {
                        infernix::GenerationStart start;
                        start.prompt.prompt_tokens =
                            static_cast<std::uint32_t>(prepared.prompt_tokens);
                        sink->on_start(start);
                    }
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
            {
                // Hosted tool_search round 1 looped -> round 2's continuation prompt omits round 1's reasoning.
                const GenerationRequest r2_prompt = backend.last_prepared();
                check(r2_prompt.messages.size() >= 3 &&
                          r2_prompt.messages[1].role == ChatRole::Assistant &&
                          r2_prompt.messages[1].reasoning_content.empty(),
                      "hosted /v1/responses round 2 did not omit looped round 1 reasoning");
            }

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
            {
                // Hosted tool_search round 1 was clean -> round 2's continuation prompt keeps round 1's reasoning.
                const GenerationRequest s2_prompt = backend.last_prepared();
                check(s2_prompt.messages.size() >= 3 &&
                          s2_prompt.messages[1].role == ChatRole::Assistant &&
                          s2_prompt.messages[1].reasoning_content == "round1 clean search reasoning",
                      "hosted /v1/responses round 2 should preserve clean round 1 reasoning");
            }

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

            // Stateful client echoing reasoning_content on /v1/chat/completions:
            // (a) tombstoned looped call id from this server is stripped even when echoed back;
            // (b) self-looped and cloned duplicate client reasoning is stripped while clean unique
            //     reasoning stays intact.
            {
                GenerationOutcome looped_chat;
                looped_chat.reasoning              = "short looped turn reasoning";
                looped_chat.thinking.loop_detected = true;
                looped_chat.tool_calls             = {infernix::GeneratedToolCall{
                                .name = "read", .arguments_json = R"({"file_path":"bad.rs"})"}};
                looped_chat.finish_reason          = infernix::FinishReason::StopToken;
                backend.enqueue(looped_chat);
                const httplib::Result c1 = client.Post(
                    "/v1/chat/completions",
                    Json{{"model", "test-model"},
                         {"messages", Json::array({Json{{"role", "user"}, {"content", "check"}}})},
                         {"tools", Json::array({Json{{"type", "function"},
                                                     {"function",
                                                      Json{{"name", "read"},
                                                           {"parameters",
                                                            Json{{"type", "object"}}}}}}})}}
                        .dump(),
                    "application/json");
                const std::string looped_chat_id =
                    c1 && c1->status == 200
                        ? Json::parse(c1->body)["choices"][0]["message"]["tool_calls"][0]["id"]
                              .get<std::string>()
                        : std::string{};
                check(!looped_chat_id.empty(), "chat looped turn returned tool call id");

                // Build a self-looped reasoning (>300 repeated words across >=3 occurrences of an 8-word passage)
                // and a cloned >=128-byte unique reasoning repeated across two turns.
                std::string self_looped;
                for (int r = 0; r < 40; ++r) {
                    self_looped += "checking the exact taplo asset pattern in catalog again ";
                }
                const std::string cloned_reason =
                    "I need stop this bizarre loop of tool calls and repeated commentary. "
                    "Should understand what is happening and inspect the exact file lines carefully.";

                GenerationOutcome c2_out;
                c2_out.text          = "done";
                c2_out.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(c2_out);
                const httplib::Result c2 = client.Post(
                    "/v1/chat/completions",
                    Json{{"model", "test-model"},
                         {"messages",
                          Json::array({
                              Json{{"role", "user"}, {"content", "check"}},
                              Json{{"role", "assistant"},
                                   {"content", ""},
                                   {"reasoning_content", "short looped turn reasoning"},
                                   {"tool_calls",
                                    Json::array({Json{{"id", looped_chat_id},
                                                      {"type", "function"},
                                                      {"function",
                                                       Json{{"name", "read"},
                                                            {"arguments", "{}"}}}}})}},
                              Json{{"role", "tool"}, {"tool_call_id", looped_chat_id}, {"content", "ok"}},
                              Json{{"role", "assistant"},
                                   {"content", ""},
                                   {"reasoning_content", self_looped},
                                   {"tool_calls",
                                    Json::array({Json{{"id", "call_ext_selfloop"},
                                                      {"type", "function"},
                                                      {"function",
                                                       Json{{"name", "read"},
                                                            {"arguments", "{}"}}}}})}},
                              Json{{"role", "tool"}, {"tool_call_id", "call_ext_selfloop"}, {"content", "ok"}},
                              Json{{"role", "assistant"},
                                   {"content", ""},
                                   {"reasoning_content", cloned_reason},
                                   {"tool_calls",
                                    Json::array({Json{{"id", "call_clone_1"},
                                                      {"type", "function"},
                                                      {"function",
                                                       Json{{"name", "read"},
                                                            {"arguments", "{}"}}}}})}},
                              Json{{"role", "tool"}, {"tool_call_id", "call_clone_1"}, {"content", "ok"}},
                              Json{{"role", "assistant"},
                                   {"content", ""},
                                   {"reasoning_content", cloned_reason},
                                   {"tool_calls",
                                    Json::array({Json{{"id", "call_clone_2"},
                                                      {"type", "function"},
                                                      {"function",
                                                       Json{{"name", "read"},
                                                            {"arguments", "{}"}}}}})}},
                              Json{{"role", "tool"}, {"tool_call_id", "call_clone_2"}, {"content", "ok"}},
                          })}}
                        .dump(),
                    "application/json");
                const GenerationRequest c2_prep = backend.last_prepared();
                check(c2 && c2->status == 200 && c2_prep.messages.size() == 9 &&
                          c2_prep.messages[1].reasoning_content.empty() &&
                          c2_prep.messages[3].reasoning_content.empty() &&
                          c2_prep.messages[5].reasoning_content == cloned_reason &&
                          c2_prep.messages[7].reasoning_content.empty(),
                      "chat ingress did not strip tombstoned, self-looped, and cloned client reasoning");
            }

            // Stored /v1/responses continuation (previous_response_id) strips looped turn's
            // reasoning from stored output_history so turn 2 does not replay it.
            {
                GenerationOutcome stored_loop;
                stored_loop.reasoning              = "stored looped turn reasoning";
                stored_loop.text                   = "partial";
                stored_loop.thinking.loop_detected = true;
                stored_loop.finish_reason          = infernix::FinishReason::StopToken;
                backend.enqueue(stored_loop);
                const httplib::Result sr1 = client.Post(
                    "/v1/responses",
                    Json{{"model", "test-model"}, {"store", true}, {"input", "go"}}.dump(),
                    "application/json");
                const std::string sr1_id =
                    sr1 && sr1->status == 200 ? Json::parse(sr1->body).value("id", "") : std::string{};
                check(!sr1_id.empty(), "stored looped /v1/responses returned response id");

                GenerationOutcome sr2_out;
                sr2_out.text          = "continued";
                sr2_out.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(sr2_out);
                const httplib::Result sr2 = client.Post(
                    "/v1/responses",
                    Json{{"model", "test-model"},
                         {"store", false},
                         {"previous_response_id", sr1_id},
                         {"input", "next"}}
                        .dump(),
                    "application/json");
                const GenerationRequest sr2_prep = backend.last_prepared();
                check(sr2 && sr2->status == 200 && sr2_prep.messages.size() == 3 &&
                          sr2_prep.messages[1].reasoning_content.empty(),
                      "stored /v1/responses continuation replayed looped turn reasoning");
            }

            // Stored /v1/responses previous_response_id continuation scrubs input_turns against
            // parent context so a cloned reasoning turn in turn 2 is neither sent in turn 2 nor
            // persisted into turn 3's stored context.
            {
                const std::string parent_reason =
                    "Unique clean parent reasoning exceeding 128 bytes so exact clone detection "
                    "catches any subsequent assistant turn that echoes it verbatim across responses.";
                GenerationOutcome p1;
                p1.reasoning     = parent_reason;
                p1.text          = "turn1 done";
                p1.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(p1);
                const httplib::Result pr1 = client.Post(
                    "/v1/responses",
                    Json{{"model", "test-model"}, {"store", true}, {"input", "start"}}.dump(),
                    "application/json");
                const std::string pr1_id =
                    pr1 && pr1->status == 200 ? Json::parse(pr1->body).value("id", "") : std::string{};
                check(!pr1_id.empty(), "parent clean /v1/responses returned id");

                GenerationOutcome p2;
                p2.text          = "turn2 done";
                p2.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(p2);
                const httplib::Result pr2 = client.Post(
                    "/v1/responses",
                    Json{{"model", "test-model"},
                         {"store", true},
                         {"previous_response_id", pr1_id},
                         {"input",
                          Json::array({
                              Json{{"type", "reasoning"},
                                   {"summary", Json::array()},
                                   {"content",
                                    Json::array({Json{{"type", "reasoning_text"},
                                                      {"text", parent_reason}}})}},
                              Json{{"role", "assistant"}, {"content", "cloned step"}},
                              Json{{"role", "user"}, {"content", "proceed"}},
                          })}}
                        .dump(),
                    "application/json");
                const std::string pr2_id =
                    pr2 && pr2->status == 200 ? Json::parse(pr2->body).value("id", "") : std::string{};
                const GenerationRequest pr2_prep = backend.last_prepared();
                check(pr2 && pr2->status == 200 && !pr2_id.empty() && pr2_prep.messages.size() == 4 &&
                          pr2_prep.messages[1].reasoning_content == parent_reason &&
                          pr2_prep.messages[2].reasoning_content.empty(),
                      "previous_response_id turn 2 did not strip input_turns clone of parent reasoning");

                GenerationOutcome p3;
                p3.text          = "turn3 done";
                p3.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(p3);
                const httplib::Result pr3 = client.Post(
                    "/v1/responses",
                    Json{{"model", "test-model"},
                         {"store", false},
                         {"previous_response_id", pr2_id},
                         {"input", "verify stored"}}
                        .dump(),
                    "application/json");
                const GenerationRequest pr3_prep = backend.last_prepared();
                check(pr3 && pr3->status == 200 && pr3_prep.messages.size() == 6 &&
                          pr3_prep.messages[1].reasoning_content == parent_reason &&
                          pr3_prep.messages[2].reasoning_content.empty(),
                      "stored /v1/responses persisted parent-cloned input_turns reasoning into turn 3");
            }

            // Anthropic /v1/messages & /v1/messages/count_tokens:
            // (a) non-streaming and streaming looped tool_use turns are tombstoned and stripped
            //     identically on both /v1/messages/count_tokens and /v1/messages;
            // (b) hosted tool_search multi-round continuation omits looped round 1 reasoning.
            {
                const Json anth_read_tool{
                    {"name", "read"},
                    {"description", "Read file"},
                    {"input_schema",
                     {{"type", "object"},
                      {"properties", {{"file_path", {{"type", "string"}}}}},
                      {"required", Json::array({"file_path"})}}}};

                // (a1) Non-streaming looped tool_use -> tombstoned -> count_tokens matches messages.
                GenerationOutcome a_loop;
                a_loop.reasoning              = "short anthropic looped reasoning";
                a_loop.thinking.loop_detected = true;
                a_loop.tool_calls             = {infernix::GeneratedToolCall{
                                .name = "read", .arguments_json = R"({"file_path":"a.rs"})"}};
                a_loop.finish_reason          = infernix::FinishReason::StopToken;
                backend.enqueue(a_loop);
                const httplib::Result a1 = client.Post(
                    "/v1/messages",
                    Json{{"model", "test-model"},
                         {"max_tokens", 128},
                         {"tools", Json::array({anth_read_tool})},
                         {"messages", Json::array({Json{{"role", "user"}, {"content", "read a.rs"}}})}}
                        .dump(),
                    "application/json");
                std::string anth_call_id;
                if (a1 && a1->status == 200) {
                    for (const Json& blk : Json::parse(a1->body).value("content", Json::array())) {
                        if (blk.value("type", "") == "tool_use") {
                            anth_call_id = blk.value("id", "");
                        }
                    }
                }
                check(!anth_call_id.empty(), "Anthropic non-streaming looped turn returned tool_use id");

                const Json anth_replay_body{
                    {"model", "test-model"},
                    {"max_tokens", 128},
                    {"tools", Json::array({anth_read_tool})},
                    {"messages",
                     Json::array({
                         Json{{"role", "user"}, {"content", "read a.rs"}},
                         Json{{"role", "assistant"},
                              {"content",
                               Json::array({
                                   Json{{"type", "thinking"},
                                        {"thinking", "short anthropic looped reasoning"}},
                                   Json{{"type", "tool_use"},
                                        {"id", anth_call_id},
                                        {"name", "read"},
                                        {"input", Json{{"file_path", "a.rs"}}}},
                               })}},
                         Json{{"role", "user"},
                              {"content",
                               Json::array({Json{{"type", "tool_result"},
                                                 {"tool_use_id", anth_call_id},
                                                 {"content", "ok"}}})}},
                     })}};
                const httplib::Result acount =
                    client.Post("/v1/messages/count_tokens", anth_replay_body.dump(), "application/json");
                const int anth_counted =
                    acount && acount->status == 200
                        ? Json::parse(acount->body).value("input_tokens", -1)
                        : -1;

                GenerationOutcome a2_out;
                a2_out.text          = "done";
                a2_out.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(a2_out);
                const httplib::Result a2 =
                    client.Post("/v1/messages", anth_replay_body.dump(), "application/json");
                const int anth_used =
                    a2 && a2->status == 200
                        ? Json::parse(a2->body).at("usage").value("input_tokens", -2)
                        : -2;
                const GenerationRequest a2_prep = backend.last_prepared();
                check(acount && acount->status == 200 && a2 && a2->status == 200 &&
                          a2_prep.messages.size() == 3 &&
                          a2_prep.messages[1].reasoning_content.empty() &&
                          anth_counted == anth_used,
                      "Anthropic tombstone strip and /v1/messages/count_tokens did not match");

                // (a2) Streaming looped tool_use -> tombstoned -> replay stripped.
                GenerationOutcome as_loop;
                as_loop.reasoning              = "short streamed anthropic looped reasoning";
                as_loop.thinking.loop_detected = true;
                as_loop.tool_calls             = {infernix::GeneratedToolCall{
                                .name = "read", .arguments_json = R"({"file_path":"b.rs"})"}};
                as_loop.finish_reason          = infernix::FinishReason::StopToken;
                backend.enqueue(as_loop);
                const httplib::Result as1 = client.Post(
                    "/v1/messages",
                    Json{{"model", "test-model"},
                         {"max_tokens", 128},
                         {"stream", true},
                         {"tools", Json::array({anth_read_tool})},
                         {"messages", Json::array({Json{{"role", "user"}, {"content", "read b.rs"}}})}}
                        .dump(),
                    "application/json");
                std::string anth_stream_call_id;
                if (as1 && as1->status == 200) {
                    std::size_t pos = 0;
                    while (pos < as1->body.size()) {
                        const std::size_t nl = as1->body.find('\n', pos);
                        const std::string line = as1->body.substr(
                            pos, nl == std::string::npos ? std::string::npos : nl - pos);
                        pos = nl == std::string::npos ? as1->body.size() : nl + 1;
                        if (line.rfind("data: ", 0) == 0) {
                            const Json ev = Json::parse(line.substr(6));
                            if (ev.value("type", "") == "content_block_start" &&
                                ev.contains("content_block") &&
                                ev["content_block"].value("type", "") == "tool_use") {
                                anth_stream_call_id = ev["content_block"].value("id", "");
                            }
                        }
                    }
                }
                check(!anth_stream_call_id.empty(), "Anthropic streaming looped turn returned tool_use id");

                GenerationOutcome as2_out;
                as2_out.text          = "stream ok";
                as2_out.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(as2_out);
                const httplib::Result as2 = client.Post(
                    "/v1/messages",
                    Json{{"model", "test-model"},
                         {"max_tokens", 128},
                         {"tools", Json::array({anth_read_tool})},
                         {"messages",
                          Json::array({
                              Json{{"role", "user"}, {"content", "read b.rs"}},
                              Json{{"role", "assistant"},
                                   {"content",
                                    Json::array({
                                        Json{{"type", "thinking"},
                                             {"thinking", "short streamed anthropic looped reasoning"}},
                                        Json{{"type", "tool_use"},
                                             {"id", anth_stream_call_id},
                                             {"name", "read"},
                                             {"input", Json{{"file_path", "b.rs"}}}},
                                    })}},
                              Json{{"role", "user"},
                                   {"content",
                                    Json::array({Json{{"type", "tool_result"},
                                                      {"tool_use_id", anth_stream_call_id},
                                                      {"content", "ok"}}})}},
                          })}}
                        .dump(),
                    "application/json");
                check(as2 && as2->status == 200 &&
                          backend.last_prepared().messages.size() == 3 &&
                          backend.last_prepared().messages[1].reasoning_content.empty(),
                      "Anthropic streaming looped turn was not tombstoned and stripped on replay");

                // (b) Anthropic hosted tool_search multi-round: looped round 1 reasoning is omitted
                //     from round 2's continuation prompt.
                const Json anth_search_tool{{"type", "tool_search_tool_regex_20251119"},
                                            {"name", "tool_search_tool_regex"}};
                Json anth_deferred = anth_read_tool;
                anth_deferred["defer_loading"] = true;

                GenerationOutcome amr1;
                amr1.reasoning              = "anthropic round1 looped search";
                amr1.thinking.loop_detected = true;
                amr1.tool_calls             = {infernix::GeneratedToolCall{
                                .name           = "tool_search_tool_regex",
                                .arguments_json = R"({"pattern":"read"})"}};
                amr1.finish_reason          = infernix::FinishReason::StopToken;
                GenerationOutcome amr2;
                amr2.text          = "found it";
                amr2.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(amr1);
                backend.enqueue(amr2);

                const httplib::Result amr_res = client.Post(
                    "/v1/messages",
                    Json{{"model", "test-model"},
                         {"max_tokens", 128},
                         {"tools", Json::array({anth_search_tool, anth_deferred})},
                         {"messages", Json::array({Json{{"role", "user"}, {"content", "find read"}}})}}
                        .dump(),
                    "application/json");
                const GenerationRequest amr_r2_prep = backend.last_prepared();
                check(amr_res && amr_res->status == 200 && amr_r2_prep.messages.size() >= 3 &&
                          amr_r2_prep.messages[1].role == ChatRole::Assistant &&
                          amr_r2_prep.messages[1].reasoning_content.empty(),
                      "Anthropic hosted tool_search round 2 did not omit looped round 1 reasoning");
            }

            // Metrics accuracy: if restore() fills a turn that strip_looped_reasoning() then drops
            // as a clone of an earlier turn, infernix_chat_reasoning_restored_total must not count it.
            {
                const auto parse_metric = [](const std::string& body, const std::string& name) -> long {
                    const std::string needle = "\n" + name + " ";
                    std::size_t pos          = body.find(needle);
                    if (pos != std::string::npos) {
                        return std::stol(body.substr(pos + needle.size()));
                    }
                    if (body.rfind(name + " ", 0) == 0) {
                        return std::stol(body.substr(name.size() + 1));
                    }
                    return -1;
                };
                const std::string dup_reason =
                    "Clean remembered reasoning longer than 128 bytes so restoring it onto a second "
                    "turn after an identical client-echoed turn triggers clone scrubbing cleanly.";
                GenerationOutcome seed_turn;
                seed_turn.reasoning     = dup_reason;
                seed_turn.tool_calls    = {infernix::GeneratedToolCall{
                       .name = "read", .arguments_json = R"({"file_path":"dup.rs"})"}};
                seed_turn.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(seed_turn);
                const httplib::Result s1 = client.Post(
                    "/v1/chat/completions",
                    Json{{"model", "test-model"},
                         {"tools", Json::array({chat_tool})},
                         {"messages", Json::array({Json{{"role", "user"}, {"content", "seed"}}})}}
                        .dump(),
                    "application/json");
                const std::string seed_id =
                    s1 && s1->status == 200
                        ? Json::parse(s1->body)["choices"][0]["message"]["tool_calls"][0]["id"]
                              .get<std::string>()
                        : std::string{};
                check(!seed_id.empty(), "metric seed turn returned tool call id");

                const httplib::Result mb = client.Get("/metrics");
                const long miss_before   = mb ? parse_metric(mb->body, "infernix_chat_reasoning_missing_total") : -1;
                const long rest_before   = mb ? parse_metric(mb->body, "infernix_chat_reasoning_restored_total") : -1;

                GenerationOutcome after_turn;
                after_turn.text          = "ok";
                after_turn.finish_reason = infernix::FinishReason::StopToken;
                backend.enqueue(after_turn);
                const httplib::Result s2 = client.Post(
                    "/v1/chat/completions",
                    Json{{"model", "test-model"},
                         {"tools", Json::array({chat_tool})},
                         {"messages",
                          Json::array({
                              Json{{"role", "user"}, {"content", "seed"}},
                              Json{{"role", "assistant"},
                                   {"content", ""},
                                   {"reasoning_content", dup_reason},
                                   {"tool_calls",
                                    Json::array({Json{{"id", "call_prior_echo"},
                                                      {"type", "function"},
                                                      {"function",
                                                       Json{{"name", "read"}, {"arguments", "{}"}}}}})}},
                              Json{{"role", "tool"}, {"tool_call_id", "call_prior_echo"}, {"content", "ok"}},
                              Json{{"role", "assistant"},
                                   {"content", ""},
                                   {"tool_calls",
                                    Json::array({Json{{"id", seed_id},
                                                      {"type", "function"},
                                                      {"function",
                                                       Json{{"name", "read"}, {"arguments", "{}"}}}}})}},
                              Json{{"role", "tool"}, {"tool_call_id", seed_id}, {"content", "ok"}},
                          })}}
                        .dump(),
                    "application/json");
                const httplib::Result ma = client.Get("/metrics");
                const long miss_after    = ma ? parse_metric(ma->body, "infernix_chat_reasoning_missing_total") : -1;
                const long rest_after    = ma ? parse_metric(ma->body, "infernix_chat_reasoning_restored_total") : -1;
                check(s2 && s2->status == 200 &&
                          backend.last_prepared().messages.size() == 5 &&
                          backend.last_prepared().messages[3].reasoning_content.empty() &&
                          miss_before >= 0 && rest_before >= 0 &&
                          miss_after == miss_before + 1 && rest_after == rest_before,
                      "metrics_.reasoning over-counted a restored turn that was subsequently scrubbed");
            }

            server.stop();
            listener.join();
        }
    }
    // Direct unit checks of ReasoningStore::mark_looped eviction/reuse and strip_looped_reasoning
    // (periodic_tail + control suffix, 512-byte prefix clone threshold, and prior_context seeding).
    {
        ReasoningStore store(2, 1 << 20);
        store.remember(std::vector<std::string>{"c1"}, "clean1");
        store.mark_looped(std::vector<std::string>{"c1"});
        store.mark_looped(std::vector<std::string>{"c2"});
        store.mark_looped(std::vector<std::string>{"c1"}); // re-mark c1, evicts older c1 entry
        std::vector<ChatTurn> turns{assistant({"c1"}, "echoed1"), assistant({"c2"}, "echoed2"),
                                    assistant({"c3"}, "clean3")};
        const std::size_t stripped = store.strip_looped(turns);
        check(stripped == 2 && turns[0].reasoning_content.empty() && turns[1].reasoning_content.empty() &&
                  turns[2].reasoning_content == "clean3",
              "mark_looped/strip_looped did not preserve re-marked id across FIFO eviction");

        // periodic_tail with appended control guidance suffix (NemoChonk default paragraph, single-line, CRLF).
        // Use a single-word periodic string (no spaces/punctuation) so repeated_passage_coverage is 0
        // and detection depends solely on periodic_tail after trimming the trailing control suffix.
        std::string periodic;
        for (int i = 0; i < 400; ++i) { periodic += "abcdef"; }
        const std::string control_para =
            "\n\nI must stop overthinking or repeating myself and directly take the next concrete "
            "action or answer the user.\n";
        const std::string control_line = "\nTime is up. Answer directly.";
        const std::string control_crlf =
            "\r\n\r\nI must stop overthinking or repeating myself.\r\n";
        const std::string clean_with_control =
            "I checked Cargo.toml, found the dependency mismatch on line 42, and have the exact patch ready." +
            control_para;
        std::vector<ChatTurn> periodic_turns{
            assistant({}, periodic + control_para),
            assistant({}, periodic + control_line),
            assistant({}, periodic + control_crlf),
            assistant({}, clean_with_control),
        };
        const std::size_t p_stripped = infernix::serve::strip_looped_reasoning(periodic_turns);
        check(p_stripped == 3 && periodic_turns[0].reasoning_content.empty() &&
                  periodic_turns[1].reasoning_content.empty() &&
                  periodic_turns[2].reasoning_content.empty() &&
                  periodic_turns[3].reasoning_content == clean_with_control,
              "strip_looped_reasoning failed on periodic_tail with trailing thinking-control suffix");

        // kPrefixCloneLen = 512: distinct turns sharing a 300-byte preamble (< 512) are preserved;
        // turns sharing a 512-byte prefix with different suffixes strip the second turn.
        std::string preamble_300;
        for (int i = 0; i < 10; ++i) { preamble_300 += "Step " + std::to_string(i) + ": verify module state. "; }
        check(preamble_300.size() >= 256U && preamble_300.size() < 512U,
              "test fixture preamble_300 must lie in [256, 512)");
        std::string prefix_512 = preamble_300;
        for (int i = 10; prefix_512.size() < 512U; ++i) {
            prefix_512 += "Item " + std::to_string(i) + ": inspect diagnostics. ";
        }
        prefix_512.resize(512U);
        std::vector<ChatTurn> prefix_turns{
            assistant({}, preamble_300 + "Now inspect alpha.cpp lines 10-20."),
            assistant({}, preamble_300 + "Now inspect beta.cpp lines 30-40."),
            assistant({}, prefix_512 + "Tail A: patch parser."),
            assistant({}, prefix_512 + "Tail B: patch emitter."),
        };
        const std::size_t px_stripped = infernix::serve::strip_looped_reasoning(prefix_turns);
        check(px_stripped == 1 && !prefix_turns[0].reasoning_content.empty() &&
                  !prefix_turns[1].reasoning_content.empty() &&
                  !prefix_turns[2].reasoning_content.empty() &&
                  prefix_turns[3].reasoning_content.empty(),
              "kPrefixCloneLen=512 did not preserve 300B shared preamble and strip 512B prefix clone");

        // prior_context seeds clone detection without modifying prior_context.
        const std::vector<ChatTurn> prior{assistant({}, prefix_512 + "Origin tail.")};
        std::vector<ChatTurn> child{assistant({}, prefix_512 + "Cloned child tail."),
                                    assistant({}, "Completely distinct reasoning text.")};
        const std::size_t ctx_stripped = infernix::serve::strip_looped_reasoning(child, prior);
        check(ctx_stripped == 1 && child[0].reasoning_content.empty() &&
                  child[1].reasoning_content == "Completely distinct reasoning text.",
              "strip_looped_reasoning(turns, prior_context) did not scrub clone of prior_context");
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " reasoning_store (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
