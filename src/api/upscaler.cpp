#include "api/generation.h"

#include "api/result.h"
#include "dgl/executor.h"
#include "dgl/models/upscaler.h"
#include "dgl/run_plan.h"
#include "model/upscaler/scale.hpp"
#include "model_loader.h"

struct sd_upscaler {
    sd::api::GenerationContext context;
    std::shared_ptr<sd::dgl::models::ImageUpscaler> model;
    sd::dgl::Graph program;
    std::string source;
    bool latent = false;  // Steppe: VAE encode -> latent upscale -> VAE decode
    bool flux2  = false;  // Steppe-Flux.2 (FLUX.2 VAE) instead of Steppe-Wan2.1 (Wan 2.1 VAE)

    explicit sd_upscaler(const sd_opt_t* options)
        : context(options, sd::api::Upscaler) {}
};

namespace sd::api {
    enum class SteppeKind { None, Wan, Flux2, Translator };

    static SteppeKind steppe_checkpoint_kind(const char* path) {
        ModelLoader loader;
        if (!path || !*path || !loader.init_from_file(path))
            return SteppeKind::None;
        const auto& tensors = loader.get_tensor_storage_map();
        if (!tensors.count("source_encoder.input_conv.weight") || !tensors.count("blocks.0.relative_bias"))
            return SteppeKind::None;
        if (tensors.count("linear_base.weight"))
            return SteppeKind::Translator;
        return tensors.count("blocks.0.qkv.weight") ? SteppeKind::Flux2 : SteppeKind::Wan;
    }

    static std::string backend_options(const ContextConfig& settings, SDBackendModule module) {
        std::string options;
        for (const auto& [name, spec] : std::map<std::string, const char*>{{"backend", settings.backend}, {"params_backend", settings.params_backend}}) {
            if (!spec || !*spec)
                continue;
            SDBackendAssignment assignment;
            std::string error;
            if (!sd_parse_backend_assignment(spec, &assignment, &error))
                throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, error);
            options += ", " + name + " = " + nlohmann::json(assignment.get(module)).dump();
        }
        return options;
    }

    static std::string steppe_upscale_source(const OptConfig& config, int repeats, bool flux2) {
        const auto& settings = config.context;
        if (!settings.vae_path || !*settings.vae_path)
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, flux2 ? "Steppe-Flux.2 upscaling requires the FLUX.2 VAE (vae_path / --vae)"
                                                               : "Steppe latent upscaling requires the Wan 2.1 VAE (vae_path / --vae)");
        return render_template(flux2 ? "upscale_steppe_flux2" : "upscale_steppe", {{"model_path", nlohmann::json(settings.model_path).dump()},
                                                  {"vae_path", nlohmann::json(settings.vae_path).dump()},
                                                  {"repeats", std::to_string(repeats)},
                                                  {"tile_size", std::to_string(config.post.tile_size)},
                                                  {"hff", nlohmann::json(config.post.steppe_hff).dump()},
                                                  {"guidance", nlohmann::json(config.post.steppe_guidance).dump()},
                                                  {"seed", std::to_string(config.post.steppe_seed)},
                                                  {"vae_options", backend_options(settings, SDBackendModule::VAE)},
                                                  {"upscaler_options", backend_options(settings, SDBackendModule::DIFFUSION)}});
    }

    static std::string upscale_source(const OptConfig& config, int repeats, bool latent, bool flux2 = false) {
        if (latent)
            return steppe_upscale_source(config, repeats, flux2);
        const auto& settings = config.context;
        std::string options  = backend_options(settings, SDBackendModule::UPSCALER);
        if (config.post.conv_direct)
            options += ", direct = true";
        return render_template("upscale", {{"model_path", nlohmann::json(settings.model_path).dump()},
                                           {"tile_size", std::to_string(config.post.tile_size)},
                                           {"repeats", std::to_string(repeats)},
                                           {"loader_options", options}});
    }
}

sd_status_t sd_upscaler_create(const sd_upscaler_opt_t* options, sd_upscaler_t** out) {
    if (out)
        *out = nullptr;
    return sd::api::call([&] {
        if (!out)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "out is required");
        auto result          = std::make_unique<sd_upscaler_t>(options);
        const auto kind      = sd::api::steppe_checkpoint_kind(result->context.model.config.context.model_path);
        if (kind == sd::api::SteppeKind::Translator)
            throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "the Steppe H3-to-FLUX.2 translator does not upscale; use it from DGL with upscale_latent");
        result->latent       = kind != sd::api::SteppeKind::None;
        result->flux2        = kind == sd::api::SteppeKind::Flux2;
        result->source       = sd::api::upscale_source(result->context.model.config, 1, result->latent, result->flux2);
        result->program      = sd::dgl::compile(result->source, sd::dgl::operations(), true);
        if (result->latent) {
            *out = result.release();
            return SD_STATUS_OK;
        }
        const auto& resource = result->program.resources.at(0);
        auto arguments       = resource.arguments;
        sd::dgl::RunEvents events({}, false);
        sd::dgl::RunEventsScope scope(events);
        sd::dgl::RunState state{result->context.execution, events};
        sd::dgl::RunPlan plan(result->program, state);
        result->model = plan.load_resource(resource.expression, *resource.operation, arguments).as<sd::dgl::models::ImageUpscaler>();
        if (result->model->get_scale() <= 0)
            throw sd::dgl::Error(SD_STATUS_LOAD_FAILED, "invalid image upscaler scale");
        *out = result.release();
        return SD_STATUS_OK;
    },
                         SD_STATUS_LOAD_FAILED);
}

void sd_upscaler_free(sd_upscaler_t* upscaler) {
    delete upscaler;
}

int sd_upscaler_get_scale(const sd_upscaler_t* upscaler) {
    sd::api::clear_error();
    if (upscaler && upscaler->latent)
        return 2;
    if (!upscaler || !upscaler->model) {
        sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "upscaler is required");
        return 0;
    }
    return upscaler->model->get_scale();
}

int sd_upscaler_probe_scale(const char* path) {
    int scale = 0;
    sd::api::call([&] {
        if (!path || !*path)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, "model_path", "model path is required");
        scale = sd::upscaling::probe_scale(path);
        return scale ? SD_STATUS_OK : sd::api::error(SD_STATUS_LOAD_FAILED, "model_path", "not a recognized RGB upscaler");
    },
                  SD_STATUS_LOAD_FAILED);
    return scale;
}

sd_status_t sd_upscale(sd_upscaler_t* upscaler, const sd_upscale_opt_t* options, sd_result_t** out) {
    if (out)
        *out = nullptr;
    return sd::api::call([&] {
        if (!out || !upscaler)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "upscaler and out are required");
        sd::api::GenerationRun request(upscaler->context);
        auto snapshot = sd::api::copy_options(options);
        sd::OptConfig config;
        const auto status = sd::api::resolve(snapshot.get(), sd::api::Upscale, config);
        if (status != SD_STATUS_OK)
            return status;
        int64_t width = config.post.image.width, height = config.post.image.height;
        const auto scale = upscaler->latent ? 2 : upscaler->model->get_scale();
        for (int i = 0; i < config.post.repeats; ++i) {
            width *= scale;
            height *= scale;
            if (width > 16384 || height > 16384 || width * height > 64 * 1024 * 1024)
                throw sd::dgl::Error(SD_STATUS_OUT_OF_RANGE, "upscaled output exceeds 16384 per axis or 64 megapixels");
        }
        const auto* input = sd::api::bound_tensor(snapshot.get(), "image");
        sd::api::GenerationProgram program;
        program.source = config.post.repeats == 1 ? upscaler->source : sd::api::upscale_source(upscaler->context.model.config, config.post.repeats, upscaler->latent, upscaler->flux2);
        program.inputs.emplace("input_image", sd::dgl::Value::object(std::shared_ptr<sd_tensor_t>(sd_tensor_retain(input), sd_tensor_free)));
        auto value  = sd::api::execute_program(upscaler->context, program, config.post.repeats == 1 ? &upscaler->program : nullptr);
        auto result = std::make_unique<sd_result_t>();
        sd::api::append_program_image(*result, value, program.source);
        *out = result.release();
        return SD_STATUS_OK;
    },
                         SD_STATUS_GENERATION_FAILED);
}
