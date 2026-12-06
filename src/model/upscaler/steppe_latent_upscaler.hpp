#ifndef __SD_MODEL_UPSCALER_STEPPE_LATENT_UPSCALER_HPP__
#define __SD_MODEL_UPSCALER_STEPPE_LATENT_UPSCALER_HPP__

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_graph_cut.h"
#include "core/ggml_runner.h"
#include "core/rng_mt19937.hpp"
#include "core/tensor.hpp"
#include "core/util.h"
#include "json.hpp"
#include "model/common/ggml_block.hpp"
#include "model_loader.h"

// Ported from TensorForger/ComfyUI-Steppe (MIT): steppe/wan_transformer.py, steppe/flux_transformer.py,
// steppe/translator_transformer.py, steppe/sampling.py and steppe/translation.py. One network covers the Wan 2.1
// upscaler, the FLUX.2 upscaler and the MiniMax-H3-Image -> FLUX.2 translator. Only the single step (distilled)
// checkpoints are supported.

namespace Steppe {
    constexpr int STEPPE_GRAPH_SIZE      = 32768;
    constexpr int WAN_CHANNELS           = 16;
    constexpr int FLUX_CHANNELS          = 32;
    constexpr int FLUX_PACKED_CHANNELS   = 4 * FLUX_CHANNELS;
    constexpr int WINDOW_SIZE            = 8;
    constexpr int WINDOW_TOKENS          = WINDOW_SIZE * WINDOW_SIZE;
    constexpr int FREQUENCY_DIM          = 256;
    constexpr float SIGMA_SCALE          = 1000.f;
    constexpr float HFF_SCALE            = 1000.f;
    constexpr float GUIDANCE_SCALE       = 500.f;
    constexpr float NORM_EPS             = 1e-6f;
    constexpr float CONDITION_RMS_EPS    = 1.1920929e-07f;  // torch rms_norm default: finfo(float32).eps
    constexpr float NOISE_SCALE_SPATIAL  = 1.0f;
    constexpr float NOISE_SCALE_TEMPORAL = 0.8f;

    static const float WAN_RESIDUAL_STD_SPATIAL[WAN_CHANNELS] = {
        0.129f, 0.221f, 0.170f, 0.153f, 0.334f, 0.249f, 0.156f, 0.212f,
        0.141f, 0.161f, 0.131f, 0.228f, 0.207f, 0.338f, 0.140f, 0.214f};
    static const float WAN_RESIDUAL_STD_TEMPORAL[WAN_CHANNELS] = {
        0.211f, 0.360f, 0.248f, 0.285f, 0.417f, 0.349f, 0.236f, 0.299f,
        0.222f, 0.302f, 0.218f, 0.387f, 0.375f, 0.469f, 0.244f, 0.300f};

    enum class Variant {
        Wan,             // Wan 2.1 latents, 2x space and/or time
        Flux,            // FLUX.2 latents, 2x space
        FluxTranslator,  // MiniMax-H3-Image latents -> FLUX.2 latents of the same image
    };

    struct UpscaleSettings {
        bool spatial     = true;
        bool temporal    = false;
        float hff        = 0.9f;  // < 0: null embedding, the model picks the sharpness
        float guidance   = 1.0f;
        uint64_t seed    = 0;
        int tile_size    = 0;  // source latent cells per tile side, 0 = one tile
        int tile_overlap = 8;  // source latent cells shared by neighbouring tiles
    };

    struct SteppeConfig {
        Variant variant              = Variant::Wan;
        int64_t width                = 1024;
        int depth                    = 24;
        int heads                    = 16;
        int64_t head_dim             = 64;
        int64_t mlp_hidden           = 4096;
        int64_t condition_dim        = 512;
        int64_t source_encoder_width = 512;
        int source_encoder_blocks    = 2;
        int64_t latent_channels      = WAN_CHANNELS;
        int64_t source_channels      = WAN_CHANNELS;
        std::vector<float> residual_std;  // FLUX.2 upscaler: from the file metadata
        bool guided = false;
        bool valid  = false;

        bool is_flux() const { return variant != Variant::Wan; }

        static SteppeConfig detect_from_weights(const String2TensorStorage& tensors,
                                                const std::string& prefix,
                                                const std::map<std::string, std::string>& metadata) {
            SteppeConfig config;
            const std::string base = prefix.empty() ? "" : prefix + ".";
            auto find              = [&](const std::string& name) -> const TensorStorage* {
                auto iter = tensors.find(base + name);
                return iter == tensors.end() ? nullptr : &iter->second;
            };
            auto count_indexed = [&](const std::string& stem, const std::string& leaf) {
                int count = 0;
                while (find(stem + std::to_string(count) + leaf) != nullptr)
                    ++count;
                return count;
            };
            if (find("blocks.0.spatial_qkv.weight"))
                config.variant = Variant::Wan;
            else if (find("blocks.0.qkv.weight"))
                config.variant = find("linear_base.weight") ? Variant::FluxTranslator : Variant::Flux;
            else {
                LOG_ERROR("steppe: unknown checkpoint layout under prefix '%s'", prefix.c_str());
                return config;
            }
            const auto* input_bias    = find("input_conv.bias");
            const auto* relative_bias = find("blocks.0.relative_bias");
            const auto* mlp_bias      = find("blocks.0.feed_forward_input.bias");
            const auto* cond_bias     = find("conditioning.sigma_projection.2.bias");
            const auto* source_bias   = find("source_encoder.input_conv.bias");
            const auto* source_weight = find("source_encoder.input_conv.weight");
            const auto* output_bias   = find("output.bias");
            if (!input_bias || !relative_bias || !mlp_bias || !cond_bias || !source_bias || !source_weight || !output_bias) {
                LOG_ERROR("steppe: checkpoint is missing core tensors under prefix '%s'", prefix.c_str());
                return config;
            }
            config.width                 = input_bias->ne[0];
            config.heads                 = static_cast<int>(relative_bias->ne[1]);
            config.mlp_hidden            = mlp_bias->ne[0];
            config.condition_dim         = cond_bias->ne[0];
            config.source_encoder_width  = source_bias->ne[0];
            config.source_channels       = source_weight->ne[2];
            config.latent_channels       = output_bias->ne[0];
            config.depth                 = count_indexed("blocks.", config.is_flux() ? ".qkv.weight" : ".spatial_qkv.weight");
            config.source_encoder_blocks = count_indexed("source_encoder.blocks.", ".conv_first.weight");
            config.guided                = find("conditioning.guidance_projection.0.weight") != nullptr;
            if (config.heads <= 0 || config.width % config.heads != 0 || config.depth <= 0 ||
                relative_bias->ne[0] != (2 * WINDOW_SIZE - 1) * (2 * WINDOW_SIZE - 1) ||
                config.latent_channels != (config.is_flux() ? FLUX_CHANNELS : WAN_CHANNELS)) {
                LOG_ERROR("steppe: unsupported checkpoint layout");
                return config;
            }
            if (config.variant == Variant::Flux) {
                auto iter = metadata.find("steppe.model_config");
                if (iter == metadata.end())
                    iter = metadata.find("model_config");
                try {
                    if (iter != metadata.end()) {
                        const auto model_config = nlohmann::json::parse(iter->second);
                        if (model_config.contains("residual_std"))
                            config.residual_std = model_config.at("residual_std").get<std::vector<float>>();
                    }
                } catch (const std::exception& error) {
                    LOG_ERROR("steppe: invalid model_config metadata: %s", error.what());
                }
                if (config.residual_std.size() != FLUX_CHANNELS) {
                    LOG_ERROR("steppe: FLUX.2 checkpoint has no residual_std in its metadata");
                    return config;
                }
            }
            config.head_dim = config.width / config.heads;
            config.valid    = true;
            LOG_VERBOSE("steppe: variant=%d width=%" PRId64 " depth=%d heads=%d mlp=%" PRId64 " cond=%" PRId64 " source=%" PRId64 "x%d in=%" PRId64 " guided=%d",
                        (int)config.variant, config.width, config.depth, config.heads, config.mlp_hidden, config.condition_dim,
                        config.source_encoder_width, config.source_encoder_blocks, config.source_channels, (int)config.guided);
            return config;
        }
    };

    static int group_norm_groups(int64_t channels) {
        int groups = static_cast<int>(std::min<int64_t>(32, channels));
        while (channels % groups != 0)
            --groups;
        return groups;
    }

    // Linear -> SiLU -> Linear over a sinusoidal embedding.
    class Projection : public GGMLBlock {
    public:
        Projection(int64_t in_dim, int64_t out_dim) {
            blocks["0"] = std::make_shared<Linear>(in_dim, out_dim, true);
            blocks["2"] = std::make_shared<Linear>(out_dim, out_dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto first  = std::dynamic_pointer_cast<Linear>(blocks["0"]);
            auto second = std::dynamic_pointer_cast<Linear>(blocks["2"]);
            return second->forward(ctx, ggml_silu(ctx->ggml_ctx, first->forward(ctx, x)));
        }
    };

    class ConditioningEncoder : public GGMLBlock {
    protected:
        int64_t condition_dim;
        bool guided;

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
            params["null_hff"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, condition_dim);
        }

    public:
        ConditioningEncoder(int64_t condition_dim, bool guided)
            : condition_dim(condition_dim), guided(guided) {
            blocks["sigma_projection"] = std::make_shared<Projection>(FREQUENCY_DIM, condition_dim);
            blocks["hff_projection"]   = std::make_shared<Projection>(FREQUENCY_DIM, condition_dim);
            if (guided)
                blocks["guidance_projection"] = std::make_shared<Projection>(FREQUENCY_DIM, condition_dim);
        }

        // Embeddings are [FREQUENCY_DIM, 1]; hff == nullptr selects the null embedding.
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* sigma, ggml_tensor* hff, ggml_tensor* guidance) {
            auto project   = [&](const char* name, ggml_tensor* x) {
                return std::dynamic_pointer_cast<Projection>(blocks[name])->forward(ctx, x);
            };
            ggml_tensor* c = project("sigma_projection", sigma);
            c              = ggml_add(ctx->ggml_ctx, c, hff ? project("hff_projection", hff) : params["null_hff"]);
            if (guided)
                c = ggml_add(ctx->ggml_ctx, c, project("guidance_projection", guidance));
            return ggml_rms_norm(ctx->ggml_ctx, c, CONDITION_RMS_EPS);
        }
    };

    class PlainResidualBlock : public GGMLBlock {
    public:
        explicit PlainResidualBlock(int64_t channels) {
            blocks["norm_first"]  = std::make_shared<GroupNorm>(group_norm_groups(channels), channels, NORM_EPS);
            blocks["conv_first"]  = std::make_shared<Conv2d>(channels, channels, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
            blocks["norm_second"] = std::make_shared<GroupNorm>(group_norm_groups(channels), channels, NORM_EPS);
            blocks["conv_second"] = std::make_shared<Conv2d>(channels, channels, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto norm_first  = std::dynamic_pointer_cast<GroupNorm>(blocks["norm_first"]);
            auto conv_first  = std::dynamic_pointer_cast<Conv2d>(blocks["conv_first"]);
            auto norm_second = std::dynamic_pointer_cast<GroupNorm>(blocks["norm_second"]);
            auto conv_second = std::dynamic_pointer_cast<Conv2d>(blocks["conv_second"]);
            auto h           = conv_first->forward(ctx, ggml_silu(ctx->ggml_ctx, norm_first->forward(ctx, x)));
            h                = conv_second->forward(ctx, ggml_silu(ctx->ggml_ctx, norm_second->forward(ctx, h)));
            return ggml_add(ctx->ggml_ctx, x, h);
        }
    };

    // x: [W, H, 4C, N] -> [2W, 2H, C, N], torch pixel_shuffle channel order (C, 2, 2).
    static ggml_tensor* pixel_shuffle_2x(ggml_context* ctx, ggml_tensor* x) {
        const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2] / 4, N = x->ne[3];
        x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), W, H, 2, 2 * C * N);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // [2(j), W, H, 2C*N]
        x = ggml_reshape_4d(ctx, x, 2 * W, H, 2, C * N);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));  // [2W, 2(i), H, C*N]
        return ggml_reshape_4d(ctx, x, 2 * W, 2 * H, C, N);
    }

    class SourceEncoder : public GGMLBlock {
    protected:
        int64_t channels;
        int num_blocks;
        bool flux;

        std::string norm_name() const { return flux ? "upsample_norm" : "spatial_norm"; }
        std::string upsample_name() const { return flux ? "upsample" : "spatial_upsample"; }

    public:
        SourceEncoder(int64_t input_channels, int64_t channels, int64_t output_channels, int num_blocks, bool flux)
            : channels(channels), num_blocks(num_blocks), flux(flux) {
            blocks["input_conv"] = std::make_shared<Conv2d>(input_channels, channels, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
            for (int i = 0; i < num_blocks; ++i)
                blocks["blocks." + std::to_string(i)] = std::make_shared<PlainResidualBlock>(channels);
            blocks[norm_name()]     = std::make_shared<GroupNorm>(group_norm_groups(channels), channels, NORM_EPS);
            blocks[upsample_name()] = std::make_shared<Conv2d>(channels, 4 * channels, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
            if (!flux)
                blocks["temporal_phases"] = std::make_shared<Conv2d>(2 * channels, 2 * channels, std::pair{1, 1});
            blocks["output"] = std::make_shared<Conv2d>(channels, output_channels, std::pair{1, 1});
        }

        // Source resolution part, over the whole image because the group norms need it.
        // source: [W, H, C, T_lr] -> [W, H, channels, T_lr]
        ggml_tensor* encode(GGMLRunnerContext* ctx, ggml_tensor* source, bool spatial) {
            auto x = std::dynamic_pointer_cast<Conv2d>(blocks["input_conv"])->forward(ctx, source);
            for (int i = 0; i < num_blocks; ++i)
                x = std::dynamic_pointer_cast<PlainResidualBlock>(blocks["blocks." + std::to_string(i)])->forward(ctx, x);
            if (spatial)
                x = ggml_silu(ctx->ggml_ctx, std::dynamic_pointer_cast<GroupNorm>(blocks[norm_name()])->forward(ctx, x));
            return x;
        }

        // Target rows [start, end) of the encoded source; the upsampling convolution reads one halo row on each side.
        // activated: output of encode() -> [W_hr, end - start, D, T_hr]
        ggml_tensor* rows(GGMLRunnerContext* ctx, ggml_tensor* activated, int64_t start, int64_t end, bool spatial, int64_t target_frames) {
            auto c = ctx->ggml_ctx;
            ggml_tensor* x;
            if (spatial) {
                const int64_t h = activated->ne[1], s = start / 2, e = end / 2;
                const int64_t a = std::max<int64_t>(0, s - 1), b = std::min<int64_t>(h, e + 1);
                x = std::dynamic_pointer_cast<Conv2d>(blocks[upsample_name()])->forward(ctx, ggml_ext_slice(ctx, activated, 1, a, b));
                x = pixel_shuffle_2x(c, ggml_ext_slice(ctx, x, 1, s - a, e - a));
            } else {
                x = ggml_ext_slice(ctx, activated, 1, start, end);
            }
            const int64_t source_frames = x->ne[3];
            if (!flux && target_frames != source_frames) {
                GGML_ASSERT(target_frames - 1 == 2 * (source_frames - 1));
                auto frame    = [&](ggml_tensor* t, int64_t begin, int64_t end) { return ggml_ext_slice(ctx, t, 3, begin, end); };
                auto previous = ggml_concat(c, frame(x, 0, 1), frame(x, 0, source_frames - 1), 3);
                auto phases   = std::dynamic_pointer_cast<Conv2d>(blocks["temporal_phases"])->forward(ctx, ggml_concat(c, x, previous, 2));
                auto odd      = ggml_add(c, frame(x, 1, source_frames), ggml_ext_slice(ctx, frame(phases, 1, source_frames), 2, 0, channels));
                auto even     = ggml_add(c, frame(x, 1, source_frames), ggml_ext_slice(ctx, frame(phases, 1, source_frames), 2, channels, 2 * channels));
                ggml_tensor* out = frame(x, 0, 1);
                for (int64_t k = 0; k < source_frames - 1; ++k) {
                    out = ggml_concat(c, out, frame(odd, k, k + 1), 3);
                    out = ggml_concat(c, out, frame(even, k, k + 1), 3);
                }
                x = out;
            }
            return std::dynamic_pointer_cast<Conv2d>(blocks["output"])->forward(ctx, x);
        }
    };

    // Raw parameter holder for the depthwise 3x3 feed-forward convolution, run with
    // ggml_conv_2d_dw_direct to avoid expanding it into a dense kernel.
    class DepthwiseConv3x3 : public GGMLBlock {
    protected:
        int64_t channels;

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
            params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, channels);
            params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        }

    public:
        explicit DepthwiseConv3x3(int64_t channels) : channels(channels) {}

        // x: [W, H, C, N]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto y = ggml_conv_2d_dw_direct(ctx->ggml_ctx, params["weight"], x, 1, 1, 1, 1, 1, 1);
            return ggml_add(ctx->ggml_ctx, y, ggml_reshape_4d(ctx->ggml_ctx, params["bias"], 1, 1, channels, 1));
        }
    };

    // Translator: fixed least squares estimate of the FLUX.2 latent from the source latent (3x3 convolution to the
    // 2x2 target tokens of every source token, pixel shuffle) plus the residual statistics, all float32.
    class LinearBase : public GGMLBlock {
    protected:
        int64_t source_channels;
        int64_t target_channels;

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
            params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, source_channels, 4 * target_channels);
            params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * target_channels);
        }

    public:
        LinearBase(int64_t source_channels, int64_t target_channels)
            : source_channels(source_channels), target_channels(target_channels) {}

        // x: [W + 2, H + 2, C_source, 1], replicate padded -> [2W, 2H, C_target, 1]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto y = ggml_ext_conv_2d(ctx, x, params["weight"], params["bias"], 1, 1, 0, 0, 1, 1, false, false, false, 1.f);
            return pixel_shuffle_2x(ctx->ggml_ctx, y);
        }
    };

    // Bands of rows bound the activation memory: only the residual stream is held at full size, attention runs on
    // whole window rows and the feed-forward reads one halo row on each side, so the result does not depend on them.
    constexpr int64_t TOKENS_PER_BAND = 16384;

    struct AttentionInputs {
        ggml_tensor* relative_index = nullptr;           // I32 [WINDOW_TOKENS * WINDOW_TOKENS], index = query * 64 + key
        std::vector<std::pair<int64_t, int64_t>> bands;  // target rows [start, end), multiples of WINDOW_SIZE
        std::vector<ggml_tensor*> shift_masks;           // per band: F32 [key, query, 1, windows per frame], 0 or -inf
    };

    static ggml_tensor* join_rows(ggml_context* c, const std::vector<ggml_tensor*>& parts, int dim) {
        ggml_tensor* out = parts[0];
        for (size_t i = 1; i < parts.size(); ++i)
            out = ggml_concat(c, out, parts[i], dim);
        return out;
    }

    class TransformerBlock : public GGMLBlock {
    protected:
        SteppeConfig config;
        int shift;

        bool flux() const { return config.is_flux(); }
        std::string qkv_name() const { return flux() ? "qkv" : "spatial_qkv"; }
        std::string attention_output_name() const { return flux() ? "attention_output" : "spatial_output"; }

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
            params["relative_bias"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (2 * WINDOW_SIZE - 1) * (2 * WINDOW_SIZE - 1), config.heads);
            if (!flux())
                params["temporal_weight"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.width, 2);
        }

        ggml_tensor* window_partition(ggml_context* c, ggml_tensor* x) {
            // [C, W, H, N] -> [C, 64, windows], window index = row + rows * (column + columns * n)
            const int64_t C = x->ne[0], W = x->ne[1], H = x->ne[2], N = x->ne[3];
            x = ggml_reshape_4d(c, ggml_cont(c, x), C * WINDOW_SIZE, W / WINDOW_SIZE, H, N);
            x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
            return ggml_reshape_3d(c, x, C, WINDOW_TOKENS, (H / WINDOW_SIZE) * (W / WINDOW_SIZE) * N);
        }

        ggml_tensor* window_merge(ggml_context* c, ggml_tensor* x, int64_t W, int64_t H, int64_t N) {
            const int64_t C = x->ne[0];
            x = ggml_reshape_4d(c, ggml_cont(c, x), C * WINDOW_SIZE, H, W / WINDOW_SIZE, N);
            x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
            return ggml_reshape_4d(c, x, C, W, H, N);
        }

        // x: [D, W, h, N], whole window rows, already cyclically shifted for shifted blocks; mask: nullptr for
        // unshifted blocks.
        ggml_tensor* spatial_attention(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* relative_index, ggml_tensor* mask) {
            auto c          = ctx->ggml_ctx;
            const int64_t D = x->ne[0], W = x->ne[1], H = x->ne[2], N = x->ne[3];
            const int64_t hd = config.head_dim, heads = config.heads;
            auto qkv        = std::dynamic_pointer_cast<Linear>(blocks[qkv_name()])->forward(ctx, x);
            auto windows    = window_partition(c, qkv);  // [3D, 64, B]
            const int64_t B = windows->ne[2];
            auto part       = [&](int index) {
                auto view = ggml_view_3d(c, windows, D, WINDOW_TOKENS, B, windows->nb[1], windows->nb[2], index * D * ggml_element_size(windows));
                return ggml_reshape_4d(c, ggml_cont(c, view), hd, heads, WINDOW_TOKENS, B);
            };
            auto q = std::dynamic_pointer_cast<RMSNorm>(blocks["query_norm"])->forward(ctx, part(0));
            auto k = std::dynamic_pointer_cast<RMSNorm>(blocks["key_norm"])->forward(ctx, part(1));
            auto v = part(2);
            q      = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));  // [hd, 64, heads, B]
            k      = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
            v      = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));  // [64, hd, heads, B]

            auto bias = ggml_get_rows(c, ggml_cont(c, ggml_transpose(c, params["relative_bias"])), relative_index);  // [heads, 4096]
            bias      = ggml_reshape_3d(c, bias, heads, WINDOW_TOKENS, WINDOW_TOKENS);
            bias      = ggml_cont(c, ggml_permute(c, bias, 2, 0, 1, 3));  // [key, query, heads]

            auto scores = ggml_mul_mat(c, k, q);  // [key, query, heads, B]
            scores      = ggml_scale(c, scores, 1.0f / std::sqrt(static_cast<float>(hd)));
            scores      = ggml_add(c, scores, bias);
            if (mask != nullptr)
                scores = ggml_add(c, scores, mask);
            scores   = ggml_soft_max(c, scores);
            auto out = ggml_mul_mat(c, v, scores);  // [hd, query, heads, B]
            out      = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));
            out      = ggml_reshape_3d(c, out, D, WINDOW_TOKENS, B);
            out      = std::dynamic_pointer_cast<Linear>(blocks[attention_output_name()])->forward(ctx, out);
            return window_merge(c, out, W, H, N);
        }

        ggml_tensor* temporal_mixing(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto c          = ctx->ggml_ctx;
            const int64_t D = x->ne[0], T = x->ne[3];
            auto gv         = std::dynamic_pointer_cast<Linear>(blocks["temporal_input"])->forward(ctx, x);
            auto gate       = ggml_ext_slice(ctx, gv, 0, 0, D);
            auto value      = ggml_ext_slice(ctx, gv, 0, D, 2 * D);
            auto first      = ggml_ext_slice(ctx, value, 3, 0, 1);
            auto previous   = ggml_concat(c, ggml_scale(c, first, 0.f), ggml_ext_slice(ctx, value, 3, 0, T - 1), 3);
            auto weight     = params["temporal_weight"];
            auto w0         = ggml_reshape_4d(c, ggml_view_1d(c, weight, D, 0), D, 1, 1, 1);
            auto w1         = ggml_reshape_4d(c, ggml_view_1d(c, weight, D, weight->nb[1]), D, 1, 1, 1);
            auto mixed      = ggml_add(c, ggml_mul(c, value, w0), ggml_mul(c, previous, w1));
            mixed           = ggml_mul(c, ggml_silu(c, gate), mixed);
            return std::dynamic_pointer_cast<Linear>(blocks["temporal_output"])->forward(ctx, mixed);
        }

        ggml_tensor* feed_forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto c = ctx->ggml_ctx;
            auto h = std::dynamic_pointer_cast<Linear>(blocks["feed_forward_input"])->forward(ctx, x);  // [F, W, H, N]
            h      = ggml_cont(c, ggml_permute(c, h, 2, 0, 1, 3));                                      // [W, H, F, N]
            h      = std::dynamic_pointer_cast<DepthwiseConv3x3>(blocks["feed_forward_conv"])->forward(ctx, h);
            h      = ggml_cont(c, ggml_permute(c, h, 1, 2, 0, 3));  // [F, W, H, N]
            h      = ggml_gelu(c, h);
            return std::dynamic_pointer_cast<Linear>(blocks["feed_forward_output"])->forward(ctx, h);
        }

    public:
        TransformerBlock(const SteppeConfig& config, bool shifted)
            : config(config), shift(shifted ? WINDOW_SIZE / 2 : 0) {
            const int64_t dim               = config.width;
            blocks["modulation.1"]          = std::make_shared<Linear>(config.condition_dim, (flux() ? 6 : 9) * dim, true);
            blocks[qkv_name()]              = std::make_shared<Linear>(dim, 3 * dim, true);
            blocks[attention_output_name()] = std::make_shared<Linear>(dim, dim, true);
            blocks["query_norm"]            = std::make_shared<RMSNorm>(config.head_dim, NORM_EPS);
            blocks["key_norm"]              = std::make_shared<RMSNorm>(config.head_dim, NORM_EPS);
            if (!flux()) {
                blocks["temporal_input"]  = std::make_shared<Linear>(dim, 2 * dim, true);
                blocks["temporal_output"] = std::make_shared<Linear>(dim, dim, true);
            }
            blocks["feed_forward_input"]  = std::make_shared<Linear>(dim, config.mlp_hidden, true);
            blocks["feed_forward_conv"]   = std::make_shared<DepthwiseConv3x3>(config.mlp_hidden);
            blocks["feed_forward_output"] = std::make_shared<Linear>(config.mlp_hidden, dim, true);
        }

        // tokens: [D, W, H, T]; condition: [condition_dim, 1]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* tokens, ggml_tensor* condition, const AttentionInputs& inputs) {
            auto c          = ctx->ggml_ctx;
            const int64_t D = config.width;
            auto modulation = std::dynamic_pointer_cast<Linear>(blocks["modulation.1"])->forward(ctx, ggml_silu(c, condition));
            auto chunk      = [&](int index) {
                return ggml_reshape_4d(c, ggml_ext_slice(ctx, modulation, 0, index * D, (index + 1) * D), D, 1, 1, 1);
            };
            auto modulate = [&](ggml_tensor* x, int index) {
                auto h = ggml_norm(c, x, NORM_EPS);
                h      = ggml_mul(c, h, ggml_scale_bias(c, chunk(index + 1), 1.f, 1.f));
                return ggml_add(c, h, chunk(index));
            };
            // Wan chunks: attention 0-2, temporal 3-5, feed-forward 6-8; FLUX.2: attention 0-2, feed-forward 3-5.
            const int ff    = flux() ? 3 : 6;
            const int64_t W = tokens->ne[1], H = tokens->ne[2];
            // Rows [start, end) of t as a contiguous copy, read after every earlier in-place update of t.
            auto rows = [&](ggml_tensor* t, int64_t start, int64_t end) {
                return ggml_cont(c, ggml_view_4d(c, t, t->ne[0], t->ne[1], end - start, t->ne[3], t->nb[1], t->nb[2], t->nb[3],
                                                 static_cast<size_t>(start) * t->nb[2]));
            };
            // t[rows start..] += delta, in place: the residual stream is held once and every band's activations
            // are freed right after its update (the update chain orders the bands).
            auto add_rows = [&](ggml_tensor* t, ggml_tensor* delta, int64_t start) {
                return ggml_acc_inplace(c, t, delta, t->nb[1], t->nb[2], t->nb[3], static_cast<size_t>(start) * t->nb[2]);
            };

            // Attention bands read and write only their own window rows, so they update the stream in place.
            // Shifted blocks roll the whole grid once so that every band holds whole windows.
            auto x = shift ? ggml_roll(c, tokens, 0, static_cast<int>(W - shift), static_cast<int>(H - shift), 0) : tokens;
            for (size_t b = 0; b < inputs.bands.size(); ++b) {
                const auto [start, end] = inputs.bands[b];
                auto attended           = spatial_attention(ctx, modulate(rows(x, start, end), 0), inputs.relative_index,
                                                            shift ? inputs.shift_masks[b] : nullptr);
                x                       = add_rows(x, ggml_mul(c, attended, chunk(2)), start);
            }
            if (shift)
                x = ggml_roll(c, x, 0, shift, shift, 0);

            if (!flux() && x->ne[3] > 1) {
                for (const auto& [start, end] : inputs.bands)
                    x = add_rows(x, ggml_mul(c, temporal_mixing(ctx, modulate(rows(x, start, end), 3)), chunk(5)), start);
            }

            // Feed-forward bands read one halo row of their neighbours, so they read the stream before this phase
            // and accumulate into one copy of it.
            auto out = ggml_dup(c, x);
            for (const auto& [start, end] : inputs.bands) {
                const int64_t top = std::max<int64_t>(0, start - 1), bottom = std::min<int64_t>(H, end + 1);
                auto h            = feed_forward(ctx, modulate(rows(x, top, bottom), ff));
                h                 = ggml_ext_slice(ctx, h, 2, start - top, end - top);
                out               = add_rows(out, ggml_mul(c, h, chunk(ff + 2)), start);
            }
            return out;
        }
    };

    class SteppeTransformer : public GGMLBlock {
    protected:
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
            if (config.variant == Variant::FluxTranslator) {
                params["residual_mean"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, config.latent_channels, 1);
                params["residual_std"]  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, config.latent_channels, 1);
            }
        }

    public:
        SteppeConfig config;

        explicit SteppeTransformer(const SteppeConfig& config) : config(config) {
            const int64_t C            = config.latent_channels;
            blocks["conditioning"]     = std::make_shared<ConditioningEncoder>(config.condition_dim, config.guided);
            if (!config.is_flux())
                blocks["frame_projection"] = std::make_shared<Projection>(FREQUENCY_DIM, config.width);
            blocks["input_conv"]     = std::make_shared<Conv2d>(2 * C, config.width, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
            blocks["source_encoder"] = std::make_shared<SourceEncoder>(config.source_channels, config.source_encoder_width, config.width,
                                                                       config.source_encoder_blocks, config.is_flux());
            for (int i = 0; i < config.depth; ++i)
                blocks["blocks." + std::to_string(i)] = std::make_shared<TransformerBlock>(config, i % 2 == 1);
            blocks["output_modulation.1"] = std::make_shared<Linear>(config.condition_dim, 2 * config.width, true);
            blocks["output"]              = std::make_shared<Linear>(config.width, C, true);
            if (config.variant == Variant::FluxTranslator)
                blocks["linear_base"] = std::make_shared<LinearBase>(config.source_channels, C);
        }

        // source: [W + 2, H + 2, 1, C_source], replicate padded -> linear base [2W, 2H, 1, C]
        ggml_tensor* forward_linear_base(GGMLRunnerContext* ctx, ggml_tensor* source) {
            auto c = ctx->ggml_ctx;
            auto x = ggml_cont(c, ggml_permute(c, source, 0, 1, 3, 2));
            x      = std::dynamic_pointer_cast<LinearBase>(blocks["linear_base"])->forward(ctx, x);
            return ggml_cont(c, ggml_permute(c, x, 0, 1, 3, 2));
        }

        // [2 * C]: residual mean then residual std of the translator
        ggml_tensor* forward_residual_statistics(GGMLRunnerContext* ctx) {
            auto c = ctx->ggml_ctx;
            return ggml_concat(c, ggml_reshape_1d(c, params["residual_mean"], config.latent_channels),
                               ggml_reshape_1d(c, params["residual_std"], config.latent_channels), 0);
        }

        // noise, aligned: [W, H, T, C]; source: [W_lr, H_lr, T_lr, C_source]; frame_embedding: [256, T] (Wan only).
        // Returns the velocity [W, H, T, C].
        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* noise,
                             ggml_tensor* aligned,
                             ggml_tensor* source,
                             ggml_tensor* sigma_embedding,
                             ggml_tensor* hff_embedding,
                             ggml_tensor* guidance_embedding,
                             ggml_tensor* frame_embedding,
                             const AttentionInputs& inputs) {
            auto c          = ctx->ggml_ctx;
            const int64_t W = noise->ne[0], H = noise->ne[1], T = noise->ne[2];
            auto channels_second = [&](ggml_tensor* x) { return ggml_cont(c, ggml_permute(c, x, 0, 1, 3, 2)); };

            auto condition = std::dynamic_pointer_cast<ConditioningEncoder>(blocks["conditioning"])
                                 ->forward(ctx, sigma_embedding, hff_embedding, guidance_embedding);
            auto stacked       = ggml_concat(c, channels_second(noise), channels_second(aligned), 2);  // [W, H, 2C, T]
            const bool spatial = W != source->ne[0];
            auto encoder       = std::dynamic_pointer_cast<SourceEncoder>(blocks["source_encoder"]);
            auto input_conv    = std::dynamic_pointer_cast<Conv2d>(blocks["input_conv"]);
            auto activated     = encoder->encode(ctx, channels_second(source), spatial);
            ggml_tensor* frames = nullptr;
            if (frame_embedding != nullptr) {
                frames = std::dynamic_pointer_cast<Projection>(blocks["frame_projection"])->forward(ctx, frame_embedding);
                frames = ggml_reshape_4d(c, frames, config.width, 1, 1, T);
            }
            // input_conv(stacked) + source_encoder(source) band by band; the 3x3 convolutions read halo rows.
            std::vector<ggml_tensor*> parts;
            for (const auto& [start, end] : inputs.bands) {
                const int64_t top = std::max<int64_t>(0, start - 1), bottom = std::min<int64_t>(H, end + 1);
                auto features     = input_conv->forward(ctx, ggml_ext_slice(ctx, stacked, 1, top, bottom));
                features          = ggml_ext_slice(ctx, features, 1, start - top, end - top);
                features          = ggml_add(c, features, encoder->rows(ctx, activated, start, end, spatial, T));  // [W, h, D, T]
                auto band         = ggml_cont(c, ggml_permute(c, features, 1, 2, 0, 3));                       // [D, W, h, T]
                if (frames != nullptr)
                    band = ggml_add(c, band, frames);
                parts.push_back(band);
            }
            auto tokens = join_rows(c, parts, 2);
            sd::ggml_graph_cut::mark_graph_cut(tokens, "steppe_upscaler.prelude", "x");

            for (int i = 0; i < config.depth; ++i) {
                auto block = std::dynamic_pointer_cast<TransformerBlock>(blocks["blocks." + std::to_string(i)]);
                tokens     = block->forward(ctx, tokens, condition, inputs);
                sd::ggml_graph_cut::mark_graph_cut(tokens, "steppe_upscaler.blocks." + std::to_string(i), "x");
            }

            auto modulation = std::dynamic_pointer_cast<Linear>(blocks["output_modulation.1"])->forward(ctx, ggml_silu(c, condition));
            auto shift      = ggml_reshape_4d(c, ggml_ext_slice(ctx, modulation, 0, 0, config.width), config.width, 1, 1, 1);
            auto scale      = ggml_reshape_4d(c, ggml_ext_slice(ctx, modulation, 0, config.width, 2 * config.width), config.width, 1, 1, 1);
            parts.clear();
            for (const auto& [start, end] : inputs.bands) {
                auto h = ggml_norm(c, ggml_ext_slice(ctx, tokens, 2, start, end), NORM_EPS);
                h      = ggml_add(c, ggml_mul(c, h, ggml_scale_bias(c, scale, 1.f, 1.f)), shift);
                parts.push_back(std::dynamic_pointer_cast<Linear>(blocks["output"])->forward(ctx, h));  // [C, W, h, T]
            }
            return ggml_cont(c, ggml_permute(c, join_rows(c, parts, 2), 3, 0, 1, 2));
        }
    };

    static std::vector<float> sinusoidal_embedding(float value, float scale) {
        const int half = FREQUENCY_DIM / 2;
        std::vector<float> out(FREQUENCY_DIM);
        for (int i = 0; i < half; ++i) {
            const float frequency = std::exp(-std::log(10000.f) * static_cast<float>(i) / static_cast<float>(half));
            const float angle     = value * scale * frequency;
            out[i]                = std::sin(angle);
            out[i + half]         = std::cos(angle);
        }
        return out;
    }

    struct SteppeLatentUpscalerRunner : public GGMLRunner {
        SteppeConfig config;
        std::unique_ptr<SteppeTransformer> model;
        std::string weight_prefix;

        SteppeLatentUpscalerRunner(ggml_backend_t backend,
                                   const String2TensorStorage& tensor_storage_map,
                                   const std::string& prefix                           = "",
                                   std::shared_ptr<RunnerWeightManager> weight_manager = nullptr,
                                   const std::map<std::string, std::string>& metadata  = {})
            : GGMLRunner(backend, weight_manager),
              config(SteppeConfig::detect_from_weights(tensor_storage_map, prefix, metadata)),
              weight_prefix(prefix) {
            if (!config.valid)
                return;
            if (!config.guided) {
                LOG_ERROR("steppe: multi step (base) checkpoints are not supported, use a 1step checkpoint");
                return;
            }
            model = std::make_unique<SteppeTransformer>(config);
            model->init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "steppe_upscaler";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            if (model)
                model->get_param_tensors(tensors, weight_prefix);
        }

        bool is_translator() const { return config.variant == Variant::FluxTranslator; }

        // Number of channels of the latent this model accepts, in the layout sd.cpp hands over.
        int64_t input_channels() const {
            switch (config.variant) {
                case Variant::Wan:
                    return WAN_CHANNELS;
                case Variant::Flux:
                    return FLUX_PACKED_CHANNELS;
                default:
                    return config.source_channels;
            }
        }

        // Edge replicate padding of [W, H, T, C] to [W + left + right, H + top + bottom, T, C].
        static sd::Tensor<float> pad_replicate(const sd::Tensor<float>& x, int64_t left, int64_t top, int64_t W, int64_t H) {
            const auto& s = x.shape();
            sd::Tensor<float> out({W, H, s[2], s[3]});
            for (int64_t p = 0; p < s[2] * s[3]; ++p)
                for (int64_t y = 0; y < H; ++y) {
                    const int64_t sy = std::clamp<int64_t>(y - top, 0, s[1] - 1);
                    for (int64_t xx = 0; xx < W; ++xx) {
                        const int64_t sx                 = std::clamp<int64_t>(xx - left, 0, s[0] - 1);
                        out.data()[(p * H + y) * W + xx] = x.data()[(p * s[1] + sy) * s[0] + sx];
                    }
                }
            return out;
        }

        // Causal frame alignment plus 2x bilinear (align_corners = False), see align_source().
        static sd::Tensor<float> align_source(const sd::Tensor<float>& x, int64_t W, int64_t H, int64_t T) {
            const auto& s    = x.shape();
            const int64_t w0 = s[0], h0 = s[1], t0 = s[2], C = s[3];
            auto taps        = [](int64_t out_size, int64_t in_size, int64_t i, int64_t& a, int64_t& b, float& f) {
                if (out_size == in_size) {
                    a = b = i;
                    f     = 0.f;
                    return;
                }
                float src = (static_cast<float>(i) + 0.5f) * static_cast<float>(in_size) / static_cast<float>(out_size) - 0.5f;
                src       = std::max(src, 0.f);
                a         = std::min<int64_t>(static_cast<int64_t>(src), in_size - 1);
                b         = std::min<int64_t>(a + 1, in_size - 1);
                f         = src - static_cast<float>(a);
            };
            sd::Tensor<float> out({W, H, T, C});
            for (int64_t ch = 0; ch < C; ++ch)
                for (int64_t t = 0; t < T; ++t) {
                    const int64_t st = T == t0 ? t : (t + 1) / 2;
                    const float* src = x.data() + (ch * t0 + st) * h0 * w0;
                    float* dst       = out.data() + (ch * T + t) * H * W;
                    for (int64_t y = 0; y < H; ++y) {
                        int64_t y0, y1;
                        float fy;
                        taps(H, h0, y, y0, y1, fy);
                        for (int64_t xx = 0; xx < W; ++xx) {
                            int64_t x0, x1;
                            float fx;
                            taps(W, w0, xx, x0, x1, fx);
                            const float top    = src[y0 * w0 + x0] * (1 - fx) + src[y0 * w0 + x1] * fx;
                            const float bottom = src[y1 * w0 + x0] * (1 - fx) + src[y1 * w0 + x1] * fx;
                            dst[y * W + xx]    = top * (1 - fy) + bottom * fy;
                        }
                    }
                }
            return out;
        }

        static sd::Tensor<int32_t> relative_index() {
            sd::Tensor<int32_t> index({WINDOW_TOKENS * WINDOW_TOKENS});
            for (int q = 0; q < WINDOW_TOKENS; ++q)
                for (int k = 0; k < WINDOW_TOKENS; ++k) {
                    const int dy                        = q / WINDOW_SIZE - k / WINDOW_SIZE + WINDOW_SIZE - 1;
                    const int dx                        = q % WINDOW_SIZE - k % WINDOW_SIZE + WINDOW_SIZE - 1;
                    index.data()[q * WINDOW_TOKENS + k] = dy * (2 * WINDOW_SIZE - 1) + dx;
                }
            return index;
        }

        // Swin mask of the cyclically shifted grid for grid rows [start, end), in window_partition() order of that
        // band.
        static sd::Tensor<float> shift_mask(int64_t W, int64_t H, int64_t start, int64_t end) {
            const int shift    = WINDOW_SIZE / 2;
            auto region_of     = [&](int64_t i, int64_t size) { return i < size - WINDOW_SIZE ? 0 : (i < size - shift ? 1 : 2); };
            const int64_t rows = (end - start) / WINDOW_SIZE, cols = W / WINDOW_SIZE;
            sd::Tensor<float> mask({WINDOW_TOKENS, WINDOW_TOKENS, 1, rows * cols});
            for (int64_t c = 0; c < cols; ++c)
                for (int64_t r = 0; r < rows; ++r) {
                    float* m   = mask.data() + (r + rows * c) * WINDOW_TOKENS * WINDOW_TOKENS;
                    auto label = [&](int t) {
                        return region_of(start + r * WINDOW_SIZE + t / WINDOW_SIZE, H) * 3 + region_of(c * WINDOW_SIZE + t % WINDOW_SIZE, W);
                    };
                    for (int q = 0; q < WINDOW_TOKENS; ++q)
                        for (int k = 0; k < WINDOW_TOKENS; ++k)
                            m[q * WINDOW_TOKENS + k] = label(q) == label(k) ? 0.f : -INFINITY;
                }
            return mask;
        }

        static sd::Tensor<float> crop(const sd::Tensor<float>& x, int64_t x0, int64_t y0, int64_t w, int64_t h) {
            const auto& s = x.shape();
            sd::Tensor<float> out({w, h, s[2], s[3]});
            for (int64_t p = 0; p < s[2] * s[3]; ++p)
                for (int64_t y = 0; y < h; ++y)
                    std::copy_n(x.data() + (p * s[1] + y0 + y) * s[0] + x0, w, out.data() + (p * h + y) * w);
            return out;
        }

        // FLUX.2 packing between [w, h, 128] (channel order (C, 2, 2), as the FLUX.2 VAE hands over) and
        // [2w, 2h, 1, 32].
        static sd::Tensor<float> unpack_flux(const float* packed, int64_t w, int64_t h) {
            sd::Tensor<float> out({2 * w, 2 * h, 1, FLUX_CHANNELS});
            for (int64_t c = 0; c < FLUX_CHANNELS; ++c)
                for (int64_t i = 0; i < 2; ++i)
                    for (int64_t j = 0; j < 2; ++j) {
                        const float* src = packed + (c * 4 + i * 2 + j) * w * h;
                        for (int64_t y = 0; y < h; ++y)
                            for (int64_t x = 0; x < w; ++x)
                                out.data()[(c * 2 * h + 2 * y + i) * 2 * w + 2 * x + j] = src[y * w + x];
                    }
            return out;
        }

        static void pack_flux(const sd::Tensor<float>& unpacked, float* packed) {
            const int64_t w = unpacked.shape()[0] / 2, h = unpacked.shape()[1] / 2;
            for (int64_t c = 0; c < FLUX_CHANNELS; ++c)
                for (int64_t i = 0; i < 2; ++i)
                    for (int64_t j = 0; j < 2; ++j) {
                        float* dst = packed + (c * 4 + i * 2 + j) * w * h;
                        for (int64_t y = 0; y < h; ++y)
                            for (int64_t x = 0; x < w; ++x)
                                dst[y * w + x] = unpacked.data()[(c * 2 * h + 2 * y + i) * 2 * w + 2 * x + j];
                    }
        }

        // Runs the network over overlapping spatial tiles of the padded source and returns the blended residual
        // (noise - velocity) on the target grid. Every tile sees slices of the one global noise and aligned source,
        // so overlapping tiles predict nearly the same residual; overlaps are blended with linear ramps.
        sd::Tensor<float> residual_tiled(int n_threads,
                                         const sd::Tensor<float>& padded,
                                         const sd::Tensor<float>& aligned,
                                         const sd::Tensor<float>& noise,
                                         int64_t multiple,
                                         const UpscaleSettings& settings) {
            const int64_t pw = padded.shape()[0], ph = padded.shape()[1];
            const int64_t W = noise.shape()[0], H = noise.shape()[1], T = noise.shape()[2], C = noise.shape()[3];
            const int64_t scale = W / pw;

            const auto sigma    = sd::Tensor<float>({FREQUENCY_DIM, 1}, sinusoidal_embedding(1.f, SIGMA_SCALE));
            const auto hff      = sd::Tensor<float>({FREQUENCY_DIM, 1}, sinusoidal_embedding(std::max(settings.hff, 0.f), HFF_SCALE));
            const auto guidance = sd::Tensor<float>({FREQUENCY_DIM, 1}, sinusoidal_embedding(settings.guidance - 1.f, GUIDANCE_SCALE));
            sd::Tensor<float> frames({FREQUENCY_DIM, T});
            for (int64_t t = 0; t < T; ++t) {
                const auto e = sinusoidal_embedding(static_cast<float>(t), 1.f);
                std::copy(e.begin(), e.end(), frames.data() + t * FREQUENCY_DIM);
            }
            const auto rel_index = relative_index();

            const int64_t tile_lr    = settings.tile_size > 0 ? std::max<int64_t>(multiple, settings.tile_size / multiple * multiple)
                                                              : std::max(pw, ph);
            const int64_t overlap_lr = std::min<int64_t>(std::max<int64_t>(0, settings.tile_overlap), tile_lr / 2);
            auto tile_starts         = [&](int64_t length) {
                std::vector<int64_t> starts;
                if (length <= tile_lr) {
                    starts.push_back(0);
                    return starts;
                }
                const int64_t step  = std::max<int64_t>(multiple, tile_lr - overlap_lr);
                const int64_t count = 1 + (length - tile_lr + step - 1) / step;
                for (int64_t i = 0; i < count; ++i)
                    starts.push_back((i * (length - tile_lr)) / (count - 1) / multiple * multiple);
                starts.back() = length - tile_lr;
                return starts;
            };
            const auto xs = tile_starts(pw), ys = tile_starts(ph);
            if (xs.size() * ys.size() > 1)
                LOG_INFO("steppe: %zu x %zu tiles of %" PRId64 " latent cells, overlap %" PRId64, xs.size(), ys.size(), tile_lr, overlap_lr);
            auto ramp = [](int64_t i, int64_t size, int64_t fade, bool lead, bool trail) {
                float w = 1.f;
                if (fade > 0 && lead)
                    w = std::min(w, (static_cast<float>(i) + 0.5f) / static_cast<float>(fade));
                if (fade > 0 && trail)
                    w = std::min(w, (static_cast<float>(size - i) - 0.5f) / static_cast<float>(fade));
                return std::max(w, 1e-4f);
            };

            sd::Tensor<float> residual({W, H, T, C});
            std::fill_n(residual.data(), residual.numel(), 0.f);
            std::vector<float> weight_sum(static_cast<size_t>(W * H), 0.f);
            const int64_t lw = std::min(tile_lr, pw), lh = std::min(tile_lr, ph);
            const int64_t tw = lw * scale, th = lh * scale;
            // Bands of whole window rows with about TOKENS_PER_BAND tokens over all frames.
            const int64_t band_rows = std::min<int64_t>(th, std::max<int64_t>(1, TOKENS_PER_BAND / (T * tw * WINDOW_SIZE)) * WINDOW_SIZE);
            std::vector<std::pair<int64_t, int64_t>> bands;
            std::vector<sd::Tensor<float>> masks;
            for (int64_t start = 0; start < th; start += band_rows) {
                bands.emplace_back(start, std::min(th, start + band_rows));
                masks.push_back(shift_mask(tw, th, bands.back().first, bands.back().second));
            }
            const size_t graph_size = std::max<size_t>(STEPPE_GRAPH_SIZE, static_cast<size_t>(config.depth) * bands.size() * 160 + 4096);
            for (int64_t ty : ys)
                for (int64_t tx : xs) {
                    const auto tile_source  = crop(padded, tx, ty, lw, lh);
                    const auto tile_noise   = crop(noise, tx * scale, ty * scale, tw, th);
                    const auto tile_aligned = crop(aligned, tx * scale, ty * scale, tw, th);
                    auto get_graph          = [&]() -> ggml_cgraph* {
                        ggml_cgraph* gf = new_graph_custom(graph_size);
                        AttentionInputs inputs;
                        inputs.relative_index = make_input(rel_index);
                        inputs.bands          = bands;
                        for (const auto& mask : masks)
                            inputs.shift_masks.push_back(make_input(mask));
                        auto runner_ctx       = get_context(gf);
                        ggml_tensor* out      = model->forward(&runner_ctx,
                                                               make_input(tile_noise),
                                                               make_input(tile_aligned),
                                                               make_input(tile_source),
                                                               make_input(sigma),
                                                               settings.hff >= 0.f ? make_input(hff) : nullptr,
                                                               make_input(guidance),
                                                               config.is_flux() ? nullptr : make_input(frames),
                                                               inputs);
                        ggml_build_forward_expand(gf, out);
                        return gf;
                    };
                    auto velocity_opt = GGMLRunner::compute(get_graph, n_threads, false, false);
                    if (!velocity_opt.has_value() || velocity_opt->empty()) {
                        runner_end();
                        LOG_ERROR("Steppe latent upscaler graph failed");
                        return {};
                    }
                    const sd::Tensor<float>& velocity = *velocity_opt;
                    const int64_t fade               = overlap_lr * scale;
                    for (int64_t y = 0; y < th; ++y) {
                        const float wy = ramp(y, th, fade, ty > 0, ty + lh < ph);
                        for (int64_t x = 0; x < tw; ++x) {
                            const float w    = wy * ramp(x, tw, fade, tx > 0, tx + lw < pw);
                            const int64_t gx = tx * scale + x, gy = ty * scale + y;
                            weight_sum[gy * W + gx] += w;
                            for (int64_t p = 0; p < T * C; ++p) {
                                const int64_t li = (p * th + y) * tw + x;
                                residual.data()[(p * H + gy) * W + gx] += w * (tile_noise.data()[li] - velocity.data()[li]);
                            }
                        }
                    }
                }
            runner_end();
            for (int64_t p = 0; p < T * C; ++p)
                for (int64_t i = 0; i < W * H; ++i)
                    residual.data()[p * W * H + i] /= weight_sum[i];
            return residual;
        }

        static sd::Tensor<float> make_noise(uint64_t seed, float scale, int64_t W, int64_t H, int64_t T, int64_t C) {
            MT19937RNG rng;
            rng.manual_seed(seed);
            sd::Tensor<float> noise({W, H, T, C}, rng.randn(static_cast<uint32_t>(W * H * T * C)));
            noise *= scale;
            return noise;
        }

        // Wan 2.1: normalized diffusion latent [W, H, T, 16] (or 5D, batch 1).
        sd::Tensor<float> compute_wan(const int n_threads, const sd::Tensor<float>& latent, const UpscaleSettings& settings) {
            if ((latent.dim() != 4 && latent.dim() != 5) || (latent.dim() == 5 && latent.shape()[4] != 1) ||
                latent.shape()[3] != WAN_CHANNELS) {
                LOG_ERROR("Steppe Wan 2.1 upscaler expects a [W, H, T, 16] Wan 2.1 latent with batch 1");
                return {};
            }
            if (!settings.spatial && !settings.temporal) {
                LOG_ERROR("Steppe latent upscaler: enable spatial and/or temporal upscaling");
                return {};
            }
            const auto& s    = latent.shape();
            const int64_t w0 = s[0], h0 = s[1], t0 = s[2];
            const sd::Tensor<float> source4d({w0, h0, t0, WAN_CHANNELS}, std::vector<float>(latent.data(), latent.data() + latent.numel()));

            const int64_t multiple = settings.spatial ? WINDOW_SIZE / 2 : WINDOW_SIZE;
            const int64_t pw       = (w0 + multiple - 1) / multiple * multiple;
            const int64_t ph       = (h0 + multiple - 1) / multiple * multiple;
            const auto padded      = pad_replicate(source4d, 0, 0, pw, ph);
            const int64_t scale    = settings.spatial ? 2 : 1;
            const int64_t W = pw * scale, H = ph * scale;
            const int64_t T    = settings.temporal ? 1 + 2 * (t0 - 1) : t0;
            const auto aligned = align_source(padded, W, H, T);
            const auto noise   = make_noise(settings.seed, settings.spatial ? NOISE_SCALE_SPATIAL : NOISE_SCALE_TEMPORAL, W, H, T, WAN_CHANNELS);
            const auto residual = residual_tiled(n_threads, padded, aligned, noise, multiple, settings);
            if (residual.empty())
                return {};

            const int64_t out_w = w0 * scale, out_h = h0 * scale;
            const float* std_table = settings.spatial ? WAN_RESIDUAL_STD_SPATIAL : WAN_RESIDUAL_STD_TEMPORAL;
            sd::Tensor<float> result({out_w, out_h, T, WAN_CHANNELS});
            for (int64_t ch = 0; ch < WAN_CHANNELS; ++ch)
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t y = 0; y < out_h; ++y)
                        for (int64_t x = 0; x < out_w; ++x) {
                            const int64_t i = ((ch * T + t) * H + y) * W + x;
                            result.data()[((ch * T + t) * out_h + y) * out_w + x] = aligned.data()[i] + std_table[ch] * residual.data()[i];
                        }
            if (!settings.spatial) {
                for (int64_t ch = 0; ch < WAN_CHANNELS; ++ch)
                    std::copy_n(source4d.data() + ch * t0 * h0 * w0, h0 * w0, result.data() + ch * T * out_h * out_w);
            }
            return restore_trailing_singleton_dims(std::move(result), static_cast<size_t>(latent.dim()));
        }

        // One FLUX.2 target image: source [w, h, 1, C_source] in model space -> unpacked FLUX.2 latent
        // [2w, 2h, 1, 32].
        sd::Tensor<float> compute_flux_image(const int n_threads, const sd::Tensor<float>& source, const UpscaleSettings& settings) {
            const int64_t w0 = source.shape()[0], h0 = source.shape()[1];
            const int64_t multiple = WINDOW_SIZE / 2;
            const int64_t pw       = (w0 + multiple - 1) / multiple * multiple;
            const int64_t ph       = (h0 + multiple - 1) / multiple * multiple;
            const auto padded      = pad_replicate(source, 0, 0, pw, ph);
            const int64_t W = 2 * pw, H = 2 * ph;

            sd::Tensor<float> aligned;
            std::vector<float> residual_mean(FLUX_CHANNELS, 0.f), residual_std = config.residual_std;
            if (is_translator()) {
                const auto halo = pad_replicate(padded, 1, 1, pw + 2, ph + 2);
                auto base_graph = [&]() -> ggml_cgraph* {
                    ggml_cgraph* gf = new_graph_custom(STEPPE_GRAPH_SIZE);
                    auto runner_ctx = get_context(gf);
                    ggml_build_forward_expand(gf, model->forward_linear_base(&runner_ctx, make_input(halo)));
                    return gf;
                };
                auto base_opt = GGMLRunner::compute(base_graph, n_threads, false, false);
                auto stats_graph = [&]() -> ggml_cgraph* {
                    ggml_cgraph* gf = new_graph_custom(256);
                    auto runner_ctx = get_context(gf);
                    ggml_build_forward_expand(gf, model->forward_residual_statistics(&runner_ctx));
                    return gf;
                };
                auto stats_opt = GGMLRunner::compute(stats_graph, n_threads, false, false);
                runner_end();
                if (!base_opt.has_value() || base_opt->empty() || !stats_opt.has_value() || stats_opt->numel() != 2 * FLUX_CHANNELS) {
                    LOG_ERROR("Steppe translator linear base failed");
                    return {};
                }
                aligned = std::move(*base_opt);
                aligned.reshape_({W, H, 1, FLUX_CHANNELS});
                std::copy_n(stats_opt->data(), FLUX_CHANNELS, residual_mean.data());
                residual_std.assign(stats_opt->data() + FLUX_CHANNELS, stats_opt->data() + 2 * FLUX_CHANNELS);
            } else {
                aligned = align_source(padded, W, H, 1);
            }

            const auto noise    = make_noise(settings.seed, NOISE_SCALE_SPATIAL, W, H, 1, FLUX_CHANNELS);
            const auto residual = residual_tiled(n_threads, padded, aligned, noise, multiple, settings);
            if (residual.empty())
                return {};
            const int64_t out_w = 2 * w0, out_h = 2 * h0;
            sd::Tensor<float> result({out_w, out_h, 1, FLUX_CHANNELS});
            for (int64_t ch = 0; ch < FLUX_CHANNELS; ++ch)
                for (int64_t y = 0; y < out_h; ++y)
                    for (int64_t x = 0; x < out_w; ++x) {
                        const int64_t i = (ch * H + y) * W + x;
                        result.data()[(ch * out_h + y) * out_w + x] =
                            aligned.data()[i] + residual_mean[ch] + residual_std[ch] * residual.data()[i];
                    }
            return result;
        }

        // FLUX.2 upscaler: diffusion latent [w, h, 128, N] -> [2w, 2h, 128, N].
        // Translator: MiniMax-H3-Image diffusion latent [w, h, 1, 24] or [w, h, 24, N] -> FLUX.2 diffusion latent
        // [w, h, 128, N] of the same image.
        sd::Tensor<float> compute_flux(const int n_threads, const sd::Tensor<float>& latent, const UpscaleSettings& settings) {
            if (settings.temporal || !settings.spatial) {
                LOG_ERROR("Steppe FLUX.2 models upscale images spatially only");
                return {};
            }
            const auto& s = latent.shape();
            if (latent.dim() < 3 || latent.dim() > 5) {
                LOG_ERROR("Steppe FLUX.2 models expect an image latent, got dim=%lld", (long long)latent.dim());
                return {};
            }
            const int64_t w = s[0], h = s[1];
            const int64_t cin = input_channels();
            int64_t count     = 1;
            bool frames_first = false;  // [w, h, 1, C] (time axis) instead of [w, h, C, N]
            if (s[2] == cin) {
                count = latent.numel() / (w * h * cin);
            } else if (latent.dim() >= 4 && s[3] == cin && s[2] == 1) {
                frames_first = true;
            } else {
                LOG_ERROR("Steppe %s expects a latent with %lld channels", is_translator() ? "H3-to-FLUX.2 translator" : "FLUX.2 upscaler",
                          (long long)cin);
                return {};
            }
            const int64_t out_w = is_translator() ? w : 2 * w, out_h = is_translator() ? h : 2 * h;
            sd::Tensor<float> result({out_w, out_h, FLUX_PACKED_CHANNELS, count});
            for (int64_t n = 0; n < count; ++n) {
                const float* frame = latent.data() + n * w * h * cin;
                sd::Tensor<float> source;
                if (is_translator()) {
                    source = sd::Tensor<float>({w, h, 1, cin}, std::vector<float>(frame, frame + w * h * cin));
                } else {
                    source = unpack_flux(frame, w, h);
                }
                UpscaleSettings frame_settings = settings;
                frame_settings.seed            = settings.seed + static_cast<uint64_t>(n);
                const auto target              = compute_flux_image(n_threads, source, frame_settings);
                if (target.empty())
                    return {};
                pack_flux(target, result.data() + n * out_w * out_h * FLUX_PACKED_CHANNELS);
            }
            SD_UNUSED(frames_first);
            if (latent.dim() == 3)
                result.reshape_({out_w, out_h, FLUX_PACKED_CHANNELS});
            return result;
        }

        sd::Tensor<float> compute(const int n_threads, const sd::Tensor<float>& latent, const UpscaleSettings& settings) {
            if (model == nullptr) {
                LOG_ERROR("Steppe latent upscaler is not loaded");
                return {};
            }
            return config.is_flux() ? compute_flux(n_threads, latent, settings) : compute_wan(n_threads, latent, settings);
        }
    };
}  // namespace Steppe

#endif  // __SD_MODEL_UPSCALER_STEPPE_LATENT_UPSCALER_HPP__
