// Oracle for xtx's tool-call grammar and output parser: the reference llama.cpp build (libllama-common +
// libllama from LLAMA_BIN, headers from LLAMA_SRC), CPU only, vocabulary only (no weights, no GPU). Build/run: tools/llama_chat_oracle.sh.
//
//   llama_chat_oracle MODEL grammar BODY.json          -> JSON {grammar, lazy, triggers, preserved, generation_prompt, prompt}
//        what llama-server would derive from an OpenAI chat request body (tools, tool_choice, parallel_tool_calls default =
//        template caps, chat_template_kwargs.enable_thinking), via common_chat_session like server-common.cpp
//   llama_chat_oracle MODEL mask SPEC.json             -> one line per step: allowed-token count and FNV-1a hash
//        SPEC = {grammar, lazy, trigger_tokens[], trigger_patterns[], seqs: [[ids]]}: for each sequence, before each token:
//        the set of tokens the grammar sampler allows (llama_sampler_apply over the whole vocabulary, ids listed when <= 64),
//        then llama_sampler_accept(token) (stops the sequence at the first token the grammar rejects)
//   llama_chat_oracle MODEL pieces                     -> per token: id, is_eog, piece hex
//   llama_chat_oracle MODEL parse BODY.json TEXT_FILE  -> JSON message {content, reasoning_content, tool_calls[{name, arguments}]}
//        the final parse of generated text for that request (common_chat_session::finish)
#include "llama.h"
#include "chat.h"
#include "common.h"
#include "sampling.h"
#include "json.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string slurp(const std::string & f) { std::ifstream i(f, std::ios::binary); std::stringstream s; s << i.rdbuf(); return s.str(); }

static common_chat_templates_inputs inputs_of(const common_json & body, const common_chat_templates * tmpls) {
    common_chat_templates_inputs in;
    in.messages    = common_chat_msgs_parse_oaicompat(body.at("messages"));
    in.tools       = body.contains("tools") ? common_chat_tools_parse_oaicompat(body.at("tools")) : std::vector<common_chat_tool>{};
    in.tool_choice = common_chat_tool_choice_parse_oaicompat(body.value("tool_choice", std::string("auto")));
    in.use_jinja   = true;
    bool par_default = true; // chat_template_caps.supports_parallel_tool_calls of the Qwen3.6 template (/props)
    in.parallel_tool_calls = body.value("parallel_tool_calls", par_default);
    in.add_generation_prompt = true;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK; // llama-server default (--reasoning-format auto -> deepseek)
    in.enable_thinking = true;
    if (body.contains("chat_template_kwargs")) {
        const auto & kw = body.at("chat_template_kwargs");
        if (kw.contains("enable_thinking")) {
            in.enable_thinking = kw.at("enable_thinking").get<bool>();
            in.chat_template_kwargs["enable_thinking"] = in.enable_thinking ? "true" : "false";
        }
    }
    if (!in.messages.empty() && in.messages.back().role == "assistant") {
        in.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
        in.add_generation_prompt  = false;
    }
    (void) tmpls;
    return in;
}

static uint64_t fnv(const std::vector<llama_token> & v) {
    uint64_t h = 1469598103934665603ull;
    for (llama_token t : v) { for (int b = 0; b < 4; b++) { h ^= (uint8_t) (t >> (8 * b)); h *= 1099511628211ull; } }
    return h;
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: see header\n"); return 1; }
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string mode = argv[2];
    try {
        if (mode == "grammar" || mode == "parse") {
            auto tmpls = common_chat_templates_init(model, "");
            common_json body = common_json::parse(slurp(argv[3]));
            auto in = inputs_of(body, tmpls.get());
            common_chat_session sess(tmpls.get(), vocab, in);
            if (mode == "grammar") {
                common_params_sampling sp;
                sess.apply_sampling(sp);
                common_json out = common_json::object();
                out["grammar"] = common_json::make(sess.grammar());
                out["lazy"] = common_json::make(sp.grammar_lazy);
                common_json trig = common_json::array();
                for (const auto & t : sp.grammar_triggers) {
                    common_json o = common_json::object();
                    o["type"] = common_json::make((int) t.type);
                    o["value"] = common_json::make(t.value);
                    o["token"] = common_json::make((int) t.token);
                    trig.push_back(o);
                }
                out["triggers"] = trig;
                common_json pres = common_json::array();
                for (auto t : sp.preserved_tokens) pres.push_back(common_json::make((int) t));
                out["preserved"] = pres;
                out["generation_prompt"] = common_json::make(sess.generation_prompt());
                out["prompt"] = common_json::make(sess.prompt().str());
                std::printf("%s\n", out.dump().c_str());
            } else if (argc > 5 && std::string(argv[5]) == "stream") {
                // feed the text token by token (as llama-server does while streaming), one line per state, then finish
                const std::string text = slurp(argv[4]);
                const auto toks = common_tokenize(vocab, text, false, true);
                auto line = [](const common_chat_msg & m) {
                    common_json o = common_json::object();
                    o["r"] = common_json::make(m.reasoning_content);
                    o["c"] = common_json::make(m.content);
                    common_json tc = common_json::array();
                    for (const auto & c : m.tool_calls) { common_json x = common_json::array(); x.push_back(common_json::make(c.name)); x.push_back(common_json::make(c.arguments)); tc.push_back(x); }
                    o["t"] = tc;
                    std::printf("%s\n", o.dump().c_str());
                };
                for (auto t : toks) {
                    common_chat_input chunk;
                    chunk.append(common_token_to_piece(vocab, t, true), t);
                    line(sess.feed(chunk));
                }
                line(sess.finish());
            } else {
                const std::string text = slurp(argv[4]);
                // the generated text as llama-server feeds it: token pieces (special tokens rendered)
                const auto msg = sess.finish(common_chat_input_tokenize(vocab, text));
                common_json out = common_json::object();
                out["content"] = common_json::make(msg.content);
                out["reasoning_content"] = common_json::make(msg.reasoning_content);
                common_json calls = common_json::array();
                for (const auto & c : msg.tool_calls) {
                    common_json o = common_json::object();
                    o["name"] = common_json::make(c.name);
                    o["arguments"] = common_json::make(c.arguments);
                    calls.push_back(o);
                }
                out["tool_calls"] = calls;
                std::printf("%s\n", out.dump().c_str());
            }
        } else if (mode == "pieces") {
            // every token: id, is_eog, piece bytes (hex) as the grammar sampler sees them (token_to_piece, special rendered)
            const int nv = llama_vocab_n_tokens(vocab);
            for (int t = 0; t < nv; t++) {
                const std::string pc = common_token_to_piece(vocab, t, true);
                std::printf("%d %d ", t, (int) llama_vocab_is_eog(vocab, t));
                for (unsigned char c : pc) std::printf("%02x", c);
                std::printf("\n");
            }
        } else if (mode == "mask") {
            common_json spec = common_json::parse(slurp(argv[3]));
            const std::string g = spec.at("grammar").get<std::string>();
            const bool lazy = spec.value("lazy", false);
            std::vector<std::string> pats;
            std::vector<const char *> patc;
            std::vector<llama_token> ttok;
            if (spec.contains("trigger_patterns")) for (size_t i = 0; i < spec.at("trigger_patterns").size(); i++) pats.push_back(spec.at("trigger_patterns")[i].get<std::string>());
            for (auto & p : pats) patc.push_back(p.c_str());
            if (spec.contains("trigger_tokens")) for (size_t i = 0; i < spec.at("trigger_tokens").size(); i++) ttok.push_back(spec.at("trigger_tokens")[i].get<int>());
            const int nv = llama_vocab_n_tokens(vocab);
            const auto & seqs = spec.at("seqs");
            for (size_t s = 0; s < seqs.size(); s++) {
                llama_sampler * gs = lazy ? llama_sampler_init_grammar_lazy_patterns(vocab, g.c_str(), "root", patc.data(), patc.size(), ttok.data(), ttok.size())
                                          : llama_sampler_init_grammar(vocab, g.c_str(), "root");
                if (!gs) { std::printf("seq %zu: grammar init failed\n", s); continue; }
                const auto & seq = seqs[s];
                std::vector<llama_token_data> cand(nv);
                for (size_t k = 0; k <= seq.size(); k++) {
                    for (int i = 0; i < nv; i++) cand[i] = { i, 0.0f, 0.0f };
                    llama_token_data_array arr = { cand.data(), (size_t) nv, -1, false };
                    llama_sampler_apply(gs, &arr);
                    std::vector<llama_token> ok;
                    for (size_t i = 0; i < arr.size; i++) if (arr.data[i].logit != -INFINITY) ok.push_back(arr.data[i].id);
                    std::sort(ok.begin(), ok.end());
                    std::printf("seq %zu step %zu count %zu hash %016llx", s, k, ok.size(), (unsigned long long) fnv(ok));
                    if (ok.size() <= 64) { std::printf(" ids"); for (auto t : ok) std::printf(" %d", t); }
                    std::printf("\n");
                    if (k == seq.size()) break;
                    const llama_token t = seq[k].get<int>();
                    if (!std::binary_search(ok.begin(), ok.end(), t)) { std::printf("seq %zu step %zu token %d rejected\n", s, k, t); break; }
                    try { llama_sampler_accept(gs, t); } catch (const std::exception & e) { std::printf("seq %zu step %zu accept threw: %s\n", s, k, e.what()); break; }
                }
                llama_sampler_free(gs);
            }
        } else { std::fprintf(stderr, "unknown mode\n"); return 1; }
    } catch (const std::exception & e) {
        std::printf("{\"error\": \"%s\"}\n", e.what());
        return 2;
    }
    llama_model_free(model);
    return 0;
}
