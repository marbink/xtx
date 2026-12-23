// Oracle for xtx's Qwen4 chat path against llama.cpp UPSTREAM master (libllama-common + libllama of the upstream image,
// headers from that source tree), CPU only, vocabulary only (no weights, no GPU). Build / run: tools/llama_chat_oracle_up.sh.
// Mirrors tools/server/server-common.cpp (oaicompat_chat_params_parse) and common/sampling.cpp of the upstream build:
//
//   oracle MODEL apply BODY.json   -> JSON {prompt, prompt_tokens, generation_prompt, prefill, grammar, lazy, triggers,
//        preserved, thinking_start, thinking_end, levels, rejected} for an OpenAI chat request body: tools, tool_choice,
//        parallel_tool_calls (default = template caps), add_generation_prompt, trailing assistant message (prefill),
//        chat_template_kwargs (incl. enable_thinking, preserve_reasoning), reasoning_effort ("none" / "off" -> thinking
//        off; levels the template rejects -> error), server defaults (enable_thinking = true, preserve_reasoning = true,
//        reasoning_format deepseek). prompt_tokens = tokenize(prompt, add_special, parse_special) as the server's
//        tokenize_input_prompts; prefill = the generation-prompt tokens the sampler feeds to the grammar first.
//        Errors: {"error": message}
//   oracle MODEL apply-cases BODIES.json -> one apply line (or {"error"}) per body of a JSON array
//   oracle MODEL mask SPEC.json    -> per step the allowed-token count and FNV-1a hash (ids listed when <= 64)
//        SPEC = {grammar, lazy, prefill[], seqs: [[ids]]}: a fresh grammar sampler per sequence (llama_sampler_init_grammar),
//        prefill tokens accepted first (common_sampler_init), then for each step the set of tokens the sampler keeps over the
//        whole vocabulary, then llama_sampler_accept(token)
//   oracle MODEL parse BODY.json TEXT [stream]  -> final parse {content, reasoning_content, tool_calls[{name, arguments}]}
//        of generated text (common_chat_session::finish); with "stream": one {r, c, t} line per fed token, then the final
//   oracle MODEL pieces            -> per token: id, is_eog, piece hex (special rendered)
//   oracle MODEL tokenize TEXTS.json -> one JSON id list per text (add_special false, parse_special true)
#include "llama.h"
#include "chat.h"
#include "common.h"
#include "sampling.h"
#include "json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string slurp(const std::string & f) { std::ifstream i(f, std::ios::binary); std::stringstream s; s << i.rdbuf(); return s.str(); }

static std::string join(const std::vector<std::string> & v, const std::string & sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); i++) { if (i) o += sep; o += v[i]; }
    return o;
}

// oaicompat_chat_params_parse (upstream) for the fields the Qwen4 path uses
static common_chat_templates_inputs inputs_of(const common_json & body, const common_chat_templates * tmpls) {
    auto caps = common_chat_templates_get_caps(tmpls);
    common_chat_templates_inputs in;
    const common_json tools = body.contains("tools") ? body.at("tools") : common_json();
    common_json tool_choice = body.contains("tool_choice") ? body.at("tool_choice") : common_json::make(std::string("auto"));
    if (!body.contains("messages")) throw std::invalid_argument("'messages' is required");
    in.messages    = common_chat_msgs_parse_oaicompat(body.at("messages"));
    in.tools       = common_chat_tools_parse_oaicompat(tools);
    in.tool_choice = common_chat_tool_choice_parse_oaicompat(tool_choice, in.tools);
    in.use_jinja   = true;
    // response_format as in server-common.cpp (oaicompat_chat_params_parse)
    if (body.contains("response_format")) {
        const auto rf = body.at("response_format");
        const std::string ty = rf.contains("type") ? rf.at("type").get<std::string>() : "";
        common_json sc = common_json::object();
        if (ty == "json_schema" && rf.contains("json_schema")) { if (rf.at("json_schema").contains("schema")) sc = rf.at("json_schema").at("schema"); }
        else if (rf.contains("schema")) sc = rf.at("schema");
        if (ty == "json_object" || ty == "json_schema") {
            if (sc.is_object() && sc.empty()) sc["type"] = "object";
            in.json_schema = sc.dump();
        } else if (!ty.empty() && ty != "text") throw std::invalid_argument("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: " + ty);
    }
    in.parallel_tool_calls = body.contains("parallel_tool_calls") ? body.at("parallel_tool_calls").get<bool>()
                                                                   : caps.at("supports_parallel_tool_calls").get<bool>();
    in.add_generation_prompt = body.contains("add_generation_prompt") ? body.at("add_generation_prompt").get<bool>() : true;
    in.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
    if (!in.messages.empty() && in.messages.back().role == "assistant") {   // prefill_assistant (server default true)
        if (in.messages.size() >= 2 && in.messages[in.messages.size() - 2].role == "assistant")
            throw std::invalid_argument("Cannot have 2 or more assistant messages at the end of the list.");
        in.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
        in.add_generation_prompt  = false;
    }
    if (in.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && !in.messages.empty() && !in.messages.back().tool_calls.empty())
        throw std::invalid_argument("Cannot continue an assistant message that contains tool calls.");
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.enable_thinking  = common_chat_templates_support_enable_thinking(tmpls);   // --reasoning auto
    in.chat_template_kwargs["preserve_reasoning"] = "true";                       // server default (common/arg.cpp)
    if (body.contains("chat_template_kwargs")) {
        const auto & kw = body.at("chat_template_kwargs");
        for (const auto & item : kw.items()) in.chat_template_kwargs[item.key()] = item.value().dump();
    }
    auto it = in.chat_template_kwargs.find("enable_thinking");
    if (it != in.chat_template_kwargs.end()) {
        if (it->second == "true") in.enable_thinking = true;
        else if (it->second == "false") in.enable_thinking = false;
        else if (!it->second.empty() && it->second[0] == '"') throw std::invalid_argument("invalid type for \"enable_thinking\" (expected boolean, got string)");
    }
    if (body.contains("reasoning_effort")) {
        const std::string re = body.at("reasoning_effort").is_string() ? body.at("reasoning_effort").get<std::string>() : std::string();
        const auto levels = caps.at("reasoning_effort_levels").get<std::vector<std::string>>();
        if (re == "none" || re == "off") {
            in.enable_thinking = false;
            if (std::find(levels.begin(), levels.end(), re) != levels.end()) in.chat_template_kwargs["reasoning_effort"] = common_json::make(re).dump();
            else in.chat_template_kwargs.erase("reasoning_effort");
        } else if (!re.empty()) {
            const auto rejected = caps.at("reasoning_effort_rejected").get<std::vector<std::string>>();
            if (std::find(rejected.begin(), rejected.end(), re) != rejected.end())
                throw std::invalid_argument("reasoning_effort \"" + re + "\" is not supported by the chat template, supported levels: " + join(levels, ", "));
            in.chat_template_kwargs["reasoning_effort"] = common_json::make(re).dump();
        }
    }
    return in;
}

static uint64_t fnv(const std::vector<llama_token> & v) {
    uint64_t h = 1469598103934665603ull;
    for (llama_token t : v) { for (int b = 0; b < 4; b++) { h ^= (uint8_t) (t >> (8 * b)); h *= 1099511628211ull; } }
    return h;
}

static common_json ids_json(const std::vector<llama_token> & v) {
    common_json a = common_json::array();
    for (auto t : v) a.push_back(common_json::make((int) t));
    return a;
}

// the apply output for one request body
static common_json apply_json(const llama_vocab * vocab, const common_chat_templates * tmpls, const common_json & body) {
    auto in = inputs_of(body, tmpls);
    common_chat_session sess(tmpls, vocab, in);
    common_params_sampling sp;
    sess.apply_sampling(sp);
    common_json out = common_json::object();
    const std::string prompt = sess.prompt().str();
    out["prompt"] = common_json::make(prompt);
    out["prompt_tokens"] = ids_json(common_tokenize(vocab, prompt, true, true));
    out["generation_prompt"] = common_json::make(sess.generation_prompt());
    // common_sampler_init: generation-prompt tokens fed to the grammar (a leading space piece skipped)
    std::vector<llama_token> pre;
    if (!sp.generation_prompt.empty()) {
        auto toks = common_tokenize(vocab, sp.generation_prompt, false, true);
        for (size_t i = 0; i < toks.size(); i++) {
            std::string piece = common_token_to_piece(vocab, toks[i], true);
            if (i == 0 && std::isspace((unsigned char) piece[0]) && !std::isspace((unsigned char) sp.generation_prompt[0])) continue;
            pre.push_back(toks[i]);
        }
    }
    out["prefill"] = ids_json(pre);
    out["grammar"] = common_json::make(common_grammar_value(sp.grammar));
    out["lazy"] = common_json::make(sp.grammar_lazy);
    common_json trig = common_json::array();
    for (const auto & t : sp.grammar_triggers) {
        common_json o = common_json::object();
        o["type"] = common_json::make((int) t.type); o["value"] = common_json::make(t.value); o["token"] = common_json::make((int) t.token);
        trig.push_back(o);
    }
    out["triggers"] = trig;
    std::vector<llama_token> pres(sp.preserved_tokens.begin(), sp.preserved_tokens.end());
    out["preserved"] = ids_json(pres);
    out["thinking_start"] = common_json::make(sess.thinking_start_tag());
    common_json te = common_json::array();
    for (const auto & t : sess.thinking_end_tags()) te.push_back(common_json::make(t));
    out["thinking_end"] = te;
    out["format"] = common_json::make(std::string(common_chat_format_name(sess.format())));
    auto caps = common_chat_templates_get_caps(tmpls);
    out["levels"] = caps.at("reasoning_effort_levels");
    out["rejected"] = caps.at("reasoning_effort_rejected");
    out["parallel_default"] = caps.at("supports_parallel_tool_calls");
    return out;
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
        if (mode == "apply-cases") {
            // a JSON array of bodies -> one apply line (or {"error"}) per body
            auto tmpls = common_chat_templates_init(model, "");
            common_json cases = common_json::parse(slurp(argv[3]));
            for (const auto & body : cases) {
                try { std::printf("%s\n", apply_json(vocab, tmpls.get(), body).dump().c_str()); }
                catch (const std::exception & e) { common_json o = common_json::object(); o["error"] = common_json::make(std::string(e.what())); std::printf("%s\n", o.dump().c_str()); }
            }
        } else if (mode == "apply" || mode == "parse") {
            auto tmpls = common_chat_templates_init(model, "");
            common_json body = common_json::parse(slurp(argv[3]));
            auto in = inputs_of(body, tmpls.get());
            common_chat_session sess(tmpls.get(), vocab, in);
            if (mode == "apply") {
                std::printf("%s\n", apply_json(vocab, tmpls.get(), body).dump().c_str());
            } else {
                const std::string text = slurp(argv[4]);
                auto msgj = [](const common_chat_msg & m) {
                    common_json o = common_json::object();
                    o["reasoning_content"] = common_json::make(m.reasoning_content);
                    o["content"] = common_json::make(m.content);
                    common_json calls = common_json::array();
                    for (const auto & c : m.tool_calls) {
                        common_json x = common_json::object();
                        x["name"] = common_json::make(c.name); x["arguments"] = common_json::make(c.arguments);
                        calls.push_back(x);
                    }
                    o["tool_calls"] = calls;
                    return o;
                };
                if (argc > 5 && std::string(argv[5]) == "stream") {
                    const auto toks = common_tokenize(vocab, text, false, true);
                    for (auto t : toks) {
                        common_chat_input chunk;
                        chunk.append(common_token_to_piece(vocab, t, true), t);
                        std::printf("%s\n", msgj(sess.feed(chunk)).dump().c_str());
                    }
                    std::printf("%s\n", msgj(sess.finish()).dump().c_str());
                } else {
                    std::printf("%s\n", msgj(sess.finish(common_chat_input_tokenize(vocab, text))).dump().c_str());
                }
            }
        } else if (mode == "tokenize") {
            common_json texts = common_json::parse(slurp(argv[3]));
            for (size_t i = 0; i < texts.size(); i++) {
                std::printf("%s\n", ids_json(common_tokenize(vocab, texts[i].get<std::string>(), false, true)).dump().c_str());
            }
        } else if (mode == "pieces") {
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
            const int nv = llama_vocab_n_tokens(vocab);
            const auto & seqs = spec.at("seqs");
            std::vector<llama_token> pre;
            if (spec.contains("prefill")) for (size_t i = 0; i < spec.at("prefill").size(); i++) pre.push_back(spec.at("prefill")[i].get<int>());
            for (size_t s = 0; s < seqs.size(); s++) {
                llama_sampler * gs = llama_sampler_init_grammar(vocab, g.c_str(), "root");
                if (!gs) { std::printf("seq %zu: grammar init failed\n", s); continue; }
                bool ok_pre = true;
                for (auto t : pre) { try { llama_sampler_accept(gs, t); } catch (const std::exception & e) { std::printf("seq %zu prefill token %d threw: %s\n", s, t, e.what()); ok_pre = false; break; } }
                if (!ok_pre) { llama_sampler_free(gs); continue; }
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
        common_json o = common_json::object();
        o["error"] = common_json::make(std::string(e.what()));
        std::printf("%s\n", o.dump().c_str());
        return 2;
    }
    llama_model_free(model);
    return 0;
}
