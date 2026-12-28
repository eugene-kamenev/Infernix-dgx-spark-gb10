#pragma once

// The reasoning of the responses that called tools, by tool-call id (--restore-tool-reasoning, candidates
// DR-02). Most OpenAI-compatible agent clients send an assistant turn back without its
// reasoning_content. Inside a tool loop the chat template renders that reasoning, so the turn's tokens
// then differ from the ones the model generated, and every later turn of the loop re-prefills from
// there. With the store, such a turn takes the reasoning its response carried, and renders as
// generated. A client that sends the reasoning itself is left as it is.

#include "serve/request.h"

#include <cstddef>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernix::serve {

// A request's assistant turns that have tool calls and arrived without reasoning, and those of them
// the store filled.
struct ReasoningRestore {
    std::size_t missing  = 0;
    std::size_t restored = 0;
};

class ReasoningStore {
public:
    // At most `max_responses` responses and `max_bytes` of reasoning; the oldest go first.
    ReasoningStore(std::size_t max_responses, std::size_t max_bytes);

    // One response's reasoning under each of its tool-call ids (nothing without either).
    void remember(std::span<const std::string> call_ids, const std::string& reasoning);

    // Marks a looped response's tool-call ids so their reasoning is never restored and any
    // client-echoed reasoning_content on those turns is stripped on replay.
    void mark_looped(std::span<const std::string> call_ids);

    // Fills each assistant turn with tool calls and no reasoning whose call ids all name one remembered
    // response. When `restored_indices` is non-null, appends each filled turn index.
    ReasoningRestore restore(std::vector<ChatTurn>& turns,
                             std::vector<std::size_t>* restored_indices = nullptr) const;

    // Strips client-echoed reasoning_content on any assistant turn whose tool-call ids were marked
    // looped by this server.
    std::size_t strip_looped(std::vector<ChatTurn>& turns) const;

    [[nodiscard]] std::size_t responses() const;

private:
    struct Entry {
        std::vector<std::string> ids;
        std::string reasoning;
    };

    std::size_t max_responses_;
    std::size_t max_bytes_;
    mutable std::mutex mutex_;
    std::list<Entry> order_; // oldest first
    std::unordered_map<std::string, std::list<Entry>::iterator> by_id_;
    std::list<std::vector<std::string>> looped_order_; // oldest first
    std::unordered_map<std::string, std::list<std::vector<std::string>>::iterator> looped_ids_;
    std::size_t bytes_ = 0;
};

// Strips assistant reasoning_content that already exhibits a reasoning loop (repeated-passage or
// periodic-tail) or verbatim-clones an earlier assistant turn's reasoning, preventing cross-turn
// prompt-copy attractors from stateful-reasoning clients. Optional `prior_context` seeds clone
// detection from earlier turns (e.g. a stored Responses parent context) without modifying them.
std::size_t strip_looped_reasoning(std::vector<ChatTurn>& turns,
                                   std::span<const ChatTurn> prior_context = {});

// The assistant turns with tool calls and no reasoning (ReasoningRestore::missing), without a store.
[[nodiscard]] std::size_t count_missing_reasoning(const std::vector<ChatTurn>& turns);

} // namespace infernix::serve
