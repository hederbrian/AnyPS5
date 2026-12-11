#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/PipelineInputsPrewarm.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawCache.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineInputs.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineJournal.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Shaders.hpp"
#include "Optimization/RequestMemoryView.hpp"
#include "Optimization/ResourceMaterializer.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include "SceShaders.hpp"
#include "ShaderCacheDirectory.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>

namespace AgcDriver::DriverDetail {
namespace {

using Graphics::PipelineShaderSha256;
using Graphics::PortableComputeInput;
using Graphics::PortableGraphicsRecipe;
using Graphics::PortableLinkedShaderRef;
using Graphics::PortableLocalShader;
using Graphics::PortableShaderSource;
using Graphics::PortableStageInput;
using Graphics::PipelineInputId;
using Stage = ShaderRecompiler::ShaderStage;
using Result = ShaderRecompiler::RecompileResult;
using Snapshot = std::shared_ptr<const ShaderSnapshot>;
using Clock = std::chrono::steady_clock;

bool pushConstants(const ShaderRecompiler::RecompileResult& result) {
    const std::array<Graphics::CompiledShader, 1> shaders{{{ShaderRecompiler::ShaderStage::Compute, &result, 0}}};
    return Graphics::PushConstantStages(shaders) != 0;
}

ShaderRecompiler::ShaderBinary registeredBinary(const ShaderSnapshot& snapshot) {
    return {ShaderRecompiler::ShaderStage::Compute, snapshot.codeAddress, snapshot.code, snapshot.headerAddress, snapshot.header};
}

PipelineShaderSha256 guestAbi(const ShaderSnapshot& snapshot) {
    Shader header;
    std::memcpy(&header, snapshot.header.data(), sizeof(header));
    std::vector<std::uint32_t> values{header.scratch_size_dw_per_thread};
    for (const auto& [offset, value] : snapshot.registeredState->shader) {
        if ((offset >= 0x207u && offset <= 0x209u) || offset == 0x212u || offset == 0x213u || offset == 0x228u) {
            values.push_back(offset);
            values.push_back(value);
        }
    }
    return Graphics::ShaderCodeSha256(values);
}

class SnapshotRuntime {
public:
    SnapshotRuntime(const ShaderRecompiler::RecompileRequest& request, const ShaderRecompiler::ShaderBinary& registered, ShaderRecompiler::MemoryRegionView memory, bool trace)
        : view(memory), reader(view.MakeRuntime(request.context.userData, request.shader.codeAddress)), trace(trace) {
        AddShader(registered);
    }

    void AddShader(const ShaderRecompiler::ShaderBinary& binary) {
        if (!binary.code.empty()) shaders.push_back({binary.codeAddress, std::as_bytes(binary.code)});
        if (!binary.header.empty()) shaders.push_back({binary.headerAddress, binary.header});
    }

    ShaderRecompiler::SrtRuntime Runtime() {
        auto runtime = reader;
        runtime.userContext = this;
        runtime.readMemory = runtime.readSpecializationMemory = &Read;
        runtime.accessible = &Covered;
        runtime.normalizeImageView = &ShaderMemory::NormalizeImageView;
        return runtime;
    }

    std::vector<ShaderRecompiler::MemoryRegion> Retained() const {
        std::vector<ShaderRecompiler::MemoryRegion> regions;
        for (auto first = words.begin(); first != words.end();) {
            const auto base = first->first;
            auto& bytes = retained.emplace_back();
            auto next = base;
            do {
                const auto value = std::as_bytes(std::span(&first->second, 1));
                bytes.insert(bytes.end(), value.begin(), value.end());
                next += sizeof(first->second);
                ++first;
            } while (first != words.end() && first->first == next);
            regions.push_back({base, bytes});
        }
        return regions;
    }

    bool Missing() const { return missing; }

private:
    static bool In(const ShaderRecompiler::MemoryRegion& region, std::uint64_t address, std::uint64_t bytes) {
        return bytes != 0 && address >= region.guestAddress && address - region.guestAddress < region.bytes.size() &&
            bytes <= region.bytes.size() - (address - region.guestAddress);
    }

    static bool Read(void* context, std::uint64_t address, std::uint32_t* value) {
        auto& self = *static_cast<SnapshotRuntime*>(context);
        for (const auto& region : self.shaders) {
            if (In(region, address, sizeof(*value))) {
                std::memcpy(value, region.bytes.data() + (address - region.guestAddress), sizeof(*value));
                return true;
            }
        }
        if (!self.reader.readMemory(self.reader.userContext, address, value)) {
            self.missing = true;
            return false;
        }
        if (self.trace) {
            self.words.try_emplace(address, *value);
            if (self.words.size() > 65536) throw std::runtime_error("portable shader read set exceeds 256 KiB");
        }
        return true;
    }

    static bool Covered(void* context, std::uint64_t address, std::uint64_t bytes) {
        const auto& self = *static_cast<SnapshotRuntime*>(context);
        return std::ranges::any_of(self.shaders, [&](const auto& region) { return In(region, address, bytes); }) ||
            self.reader.accessible(self.reader.userContext, address, bytes);
    }

    std::vector<ShaderRecompiler::MemoryRegion> shaders;
    ShaderRecompiler::RequestMemoryView view;
    ShaderRecompiler::SrtRuntime reader;
    bool trace;
    bool missing = false;
    std::map<std::uint64_t, std::uint32_t> words;
    mutable std::vector<std::vector<std::byte>> retained;
};

std::shared_ptr<const ShaderRecompiler::RecompileResult> translate(ShaderRecompiler::RecompileRequest request, SnapshotRuntime& memory) {
    while (true) {
        try {
            const auto prepared = ShaderRecompiler::PrepareShader(request);
            const auto capture = ShaderRecompiler::CaptureResources(request, memory.Runtime(), *prepared);
            if (memory.Missing()) throw std::runtime_error("portable shader request needs unavailable memory");
            return ShaderRecompiler::MaterializeShader(request, *capture, *prepared);
        } catch (const ShaderRecompiler::ConvertedSampleRequired&) {
            if (request.context.convertedSamples) throw;
            request.context.convertedSamples = true;
        } catch (const ShaderRecompiler::LayerRowSamplesRequired&) {
            if (request.context.layerRowSamples) throw;
            request.context.layerRowSamples = true;
        }
    }
}

std::filesystem::path configuredPath(const char* value) {
    if (value == nullptr || *value == '\0') return {};
    return std::filesystem::absolute(value).lexically_normal();
}

PortableShaderSource shaderSource(std::uint64_t address) {
    if (address == NullPixelProgramAddress()) return PortableShaderSource::NullPixel;
    if (address == DepthCopyPixelProgramAddress(false)) return PortableShaderSource::DepthCopy;
    if (address == DepthCopyPixelProgramAddress(true)) return PortableShaderSource::DepthCopyMsaa;
    if (address == StencilCopyPixelProgramAddress(false)) return PortableShaderSource::StencilCopy;
    if (address == StencilCopyPixelProgramAddress(true)) return PortableShaderSource::StencilCopyMsaa;
    return PortableShaderSource::Registered;
}

PipelineShaderSha256 graphicsAbi(const ShaderSnapshot& snapshot) {
    Shader header;
    std::memcpy(&header, snapshot.header.data(), sizeof(header));
    std::vector<std::uint32_t> values{header.version, snapshot.type, header.scratch_size_dw_per_thread};
    if (const auto mode = RegisteredFloatMode(snapshot)) {
        values.insert(values.end(), {mode->floatMode, mode->dx10Clamp, mode->ieeeMode, mode->fp16Overflow});
    }
    constexpr std::array resourceRegisters{0x00au, 0x00bu, 0x04au, 0x04bu, 0x08au, 0x08bu, 0x10au, 0x10bu};
    for (const auto offset : resourceRegisters) {
        const auto found = snapshot.registeredState->shader.find(offset);
        if (found != snapshot.registeredState->shader.end()) values.insert(values.end(), {offset, found->second});
    }
    return Graphics::ShaderCodeSha256(values);
}

struct ShaderKey {
    PortableShaderSource source;
    PipelineShaderSha256 digest;
    auto operator<=>(const ShaderKey&) const = default;
};

ShaderKey shaderKey(const ShaderSnapshot& snapshot) {
    const auto source = shaderSource(snapshot.codeAddress);
    return {source, source == PortableShaderSource::Registered ? Graphics::ShaderCodeSha256(snapshot.code) : PipelineShaderSha256{}};
}

PortableLocalShader localShader(const ShaderSnapshot& snapshot, Stage stage, const ShaderKey& key, const PipelineShaderSha256& abi) {
    return {{stage, snapshot.codeAddress, snapshot.code, snapshot.headerAddress, snapshot.header}, key.source, key.digest, abi};
}

bool matchesStage(const ShaderSnapshot& snapshot, Stage stage) {
    switch (stage) {
        case Stage::Compute: return snapshot.type == 0;
        case Stage::Fragment: return snapshot.type == 1;
        case Stage::Vertex:
        case Stage::TessellationEvaluation: return snapshot.type == 2;
        case Stage::Geometry: return snapshot.type == 4 || snapshot.type == 6;
        case Stage::Mesh: return snapshot.type == 2 || snapshot.type == 4 || snapshot.type == 6;
        case Stage::Local: return snapshot.type == 3 || snapshot.type == 5;
        case Stage::TessellationControl: return snapshot.type == 3 || snapshot.type == 7;
    }
    return false;
}

void reportShaderRange(const PipelineInputId& id, const ShaderRecompiler::ShaderBinary& binary) {
    std::fprintf(stderr, "[pipeline-inputs] shader-range %016llx%016llx %llu %zu %llu %zu\n",
        static_cast<unsigned long long>(id[1]), static_cast<unsigned long long>(id[0]),
        static_cast<unsigned long long>(binary.codeAddress), binary.code.size_bytes(),
        static_cast<unsigned long long>(binary.headerAddress), binary.header.size());
}

bool registeredShader(const ShaderSnapshot& snapshot) {
    return snapshot.registeredState != nullptr && !snapshot.code.empty() && snapshot.header.size() >= sizeof(Shader);
}

bool registeredCompute(const ShaderSnapshot& snapshot) {
    return snapshot.type == 0 && registeredShader(snapshot);
}

struct ListedStage {
    PortableStageInput input;
    std::vector<Stage> linkedStages;
};

struct DeviceInputs {
    struct Registered {
        Snapshot snapshot;
        PipelineShaderSha256 abi;
    };
    std::map<ShaderKey, std::vector<Registered>> shaders;
    std::set<PipelineInputId> scheduled;
    std::set<PipelineInputId> scheduledGraphicsKeys;
    struct TranslatedStage {
        Stage stage;
        std::uint32_t pushOffset;
        std::shared_ptr<const Result> result;
    };
    std::map<PipelineInputId, TranslatedStage> translated;
    std::map<std::pair<Stage, ShaderRecompiler::PipelineIdentity>, PipelineInputId> stageIds;
    std::atomic<std::uint64_t> queued{0}, completed{0}, pending{0}, failed{0};
    std::atomic<std::uint64_t> computeQueued{0}, computeCompleted{0}, computePending{0}, computeFailed{0};
    std::atomic<std::uint64_t> graphicsQueued{0}, graphicsCompleted{0}, graphicsPending{0}, graphicsFailed{0};
    bool builtins = false;
    std::atomic<bool> retired{false};
};

using ComputeOutputKey = std::tuple<ShaderRecompiler::PipelineIdentity, bool, bool>;
using StageOutputKey = std::tuple<Stage, ShaderRecompiler::PipelineIdentity, bool, bool>;

ComputeOutputKey computeOutputKey(const PortableComputeInput& input) {
    return {input.output, input.pushConstants, input.gcnGuest};
}

StageOutputKey stageOutputKey(const PortableStageInput& input) {
    return {input.stage, input.output, input.fixedPushSlots, input.gcnGuest};
}

struct Prewarm {
    using Pipeline = std::pair<ShaderRecompiler::PipelineIdentity, bool>;
    const std::filesystem::path record = configuredPath(std::getenv("APS5_PIPELINE_INPUTS_RECORD"));
    const std::filesystem::path list = configuredPath(std::getenv("APS5_PIPELINE_INPUTS_LIST"));
    const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    std::map<PipelineShaderSha256, std::vector<PortableComputeInput>> compute;
    std::map<ShaderKey, std::vector<const ListedStage*>> dependentStages;
    std::vector<ListedStage> stages;
    std::vector<PortableGraphicsRecipe> graphics;
    std::map<PipelineInputId, std::vector<const PortableGraphicsRecipe*>> dependentGraphics;
    std::set<ComputeOutputKey> recordedComputeOutputs;
    std::map<StageOutputKey, PipelineInputId> recordedStageOutputs;
    std::atomic<bool> stopping{false};
    std::mutex mutex;
    std::condition_variable changed;
    std::map<std::uint64_t, std::shared_ptr<DeviceInputs>> devices;
    std::map<VkDevice, std::shared_ptr<DeviceInputs>> graphicsDevices;
    std::set<ComputeOutputKey> observed;
    std::set<std::tuple<std::uint64_t, Stage, ShaderRecompiler::PipelineIdentity>> observedStages;
    std::set<std::pair<VkDevice, std::uint64_t>> firstGraphicsUse;
    std::set<std::pair<VkDevice, std::uint64_t>> recordedGraphicsKeys;
    std::set<PipelineInputId> recorded;
    std::mutex fileMutex;
    std::set<std::pair<std::uint64_t, Pipeline>> firstComputeUse;
    std::size_t computeListed = 0;
    std::size_t errors = 0;
    std::atomic<std::uint64_t> queued{0}, completed{0}, pending{0}, computePendingJobs{0}, cancelled{0};
    std::atomic<std::uint64_t> computeBuilt{0}, computeReady{0}, computePending{0}, computeFailed{0};
    std::atomic<std::uint64_t> stageTranslated{0}, stageFailed{0};
    std::atomic<std::uint64_t> computeDeduped{0}, stagesDeduped{0}, graphicsDeduped{0}, graphicsRuntimeDeduped{0};
    std::atomic<std::uint64_t> graphicsBuilt{0}, graphicsPresent{0}, graphicsUnretained{0}, graphicsAtUse{0}, graphicsReady{0}, graphicsGenerated{0}, graphicsFailed{0};
    std::atomic<std::uint64_t> holds{0}, holdMs{0}, holdTimeouts{0}, holdPresents{0};

    Prewarm() {
        if (list.empty()) {
            if (!record.empty()) IndexRecorded(Graphics::ReadPipelineInputs(record));
            return;
        }
        auto contents = Graphics::ReadPipelineInputs(list);
        if (!record.empty()) {
            if (record == list) IndexRecorded(contents);
            else IndexRecorded(Graphics::ReadPipelineInputs(record));
        }
        std::set<ComputeOutputKey> seenCompute;
        for (auto& input : contents.portableCompute) {
            if (!input.output.Empty() && !seenCompute.insert(computeOutputKey(input)).second) {
                ++computeDeduped;
                continue;
            }
            ++computeListed;
            compute[input.shaderSha256].push_back(std::move(input));
        }
        std::map<StageOutputKey, PipelineInputId> canonicalStages;
        std::map<PipelineInputId, PipelineInputId> stageAlias;
        stages.reserve(contents.portableStages.size());
        for (auto& input : contents.portableStages) {
            try {
                const auto decoded = ShaderRecompiler::RequestSerializer{}.Deserialize(input.request);
                if (!decoded.request.graphics || decoded.request.graphics->linkedPrograms.size() != input.linkedShaders.size()) continue;
                if (!input.output.Empty()) {
                    const auto [canonical, inserted] = canonicalStages.try_emplace(stageOutputKey(input), input.id);
                    if (!inserted) {
                        stageAlias[input.id] = canonical->second;
                        ++stagesDeduped;
                        continue;
                    }
                }
                auto& stage = stages.emplace_back(ListedStage{std::move(input), {}});
                std::set<ShaderKey> dependencies{{stage.input.shaderSource, stage.input.shaderSha256}};
                for (std::size_t i = 0; i < stage.input.linkedShaders.size(); ++i) {
                    const auto& ref = stage.input.linkedShaders[i];
                    dependencies.insert({ref.shaderSource, ref.shaderSha256});
                    stage.linkedStages.push_back(decoded.request.graphics->linkedPrograms[i].binary.stage);
                }
                for (const auto& key : dependencies) dependentStages[key].push_back(&stage);
            } catch (const std::runtime_error& error) {
                Error("load stage", error.what());
                ++stageFailed;
            }
        }
        std::set<PipelineInputId> seenGraphics;
        graphics.reserve(contents.portableGraphics.size());
        for (auto& recipe : contents.portableGraphics) {
            for (auto& stage : recipe.stages) {
                if (const auto alias = stageAlias.find(stage.stageInputId); alias != stageAlias.end()) stage.stageInputId = alias->second;
            }
            recipe.id = Graphics::PortableGraphicsRecipeId(recipe);
            if (!seenGraphics.insert(recipe.id).second) {
                ++graphicsDeduped;
                continue;
            }
            graphics.push_back(std::move(recipe));
        }
        for (const auto& recipe : graphics) {
            std::set<PipelineInputId> dependencies;
            for (const auto& stage : recipe.stages) dependencies.insert(stage.stageInputId);
            for (const auto& id : dependencies) dependentGraphics[id].push_back(&recipe);
        }
        if (record == list) {
            for (const auto& [digest, inputs] : compute) {
                for (const auto& input : inputs) recorded.insert(input.id);
            }
            for (const auto& stage : stages) recorded.insert(stage.input.id);
            for (const auto& recipe : graphics) recorded.insert(recipe.id);
        }
        std::fprintf(stderr, "[pipeline-inputs] load compute=%zu stages=%zu graphics=%zu skipped_categories=%zu valid=%u dedup_compute=%llu dedup_stages=%llu dedup_graphics=%llu\n",
            computeListed, stages.size(), graphics.size(), contents.skipped.size(), static_cast<unsigned>(contents.headerValid),
            static_cast<unsigned long long>(computeDeduped.load()), static_cast<unsigned long long>(stagesDeduped.load()),
            static_cast<unsigned long long>(graphicsDeduped.load()));
    }

    void IndexRecorded(const Graphics::PipelineInputsContents& existing) {
        for (const auto& input : existing.portableCompute) {
            recorded.insert(input.id);
            if (!input.output.Empty()) recordedComputeOutputs.insert(computeOutputKey(input));
        }
        for (const auto& input : existing.portableStages) {
            recorded.insert(input.id);
            if (!input.output.Empty()) recordedStageOutputs.try_emplace(stageOutputKey(input), input.id);
        }
        for (const auto& recipe : existing.portableGraphics) recorded.insert(recipe.id);
    }

    void Error(const char* operation, const char* reason) {
        std::lock_guard lock(mutex);
        if (errors++ < 20) std::fprintf(stderr, "[pipeline-inputs] %s skipped: %.240s\n", operation, reason);
    }

    template<typename TInput>
    bool Append(const TInput& input, bool (*append)(const std::filesystem::path&, const TInput&)) {
        std::lock_guard lock(fileMutex);
        if (recorded.contains(input.id)) return false;
        const bool added = append(record, input);
        recorded.insert(input.id);
        return added;
    }
};

Prewarm& state() {
    static auto& prewarm = *new Prewarm;
    return prewarm;
}

std::shared_ptr<DeviceInputs> deviceInputs(Prewarm& prewarm, const VulkanDevice& device) {
    auto& inputs = prewarm.devices[device.Serial()];
    if (!inputs) {
        inputs = std::make_shared<DeviceInputs>();
        prewarm.graphicsDevices[device.Device()] = inputs;
    }
    return inputs;
}

class Work {
public:
    Work(Prewarm& prewarm, std::shared_ptr<DeviceInputs> inputs, std::atomic<std::uint64_t>& failed, bool computeJob)
        : prewarm(prewarm), inputs(std::move(inputs)), failed(failed), computeJob(computeJob) {
        ++this->inputs->queued;
        ++this->inputs->pending;
        ++(computeJob ? this->inputs->computeQueued : this->inputs->graphicsQueued);
        ++(computeJob ? this->inputs->computePending : this->inputs->graphicsPending);
        ++prewarm.queued;
        ++prewarm.pending;
        if (computeJob) ++prewarm.computePendingJobs;
    }

    ~Work() {
        if (!succeeded && !skipped) {
            if (prewarm.stopping.load(std::memory_order_acquire) || inputs->retired.load(std::memory_order_acquire)) {
                ++prewarm.cancelled;
            } else {
                ++failed;
                ++inputs->failed;
                ++(computeJob ? inputs->computeFailed : inputs->graphicsFailed);
            }
        }
        ++inputs->completed;
        ++(computeJob ? inputs->computeCompleted : inputs->graphicsCompleted);
        --(computeJob ? inputs->computePending : inputs->graphicsPending);
        --inputs->pending;
        inputs->pending.notify_all();
        ++prewarm.completed;
        --prewarm.pending;
        if (computeJob) --prewarm.computePendingJobs;
        prewarm.changed.notify_all();
    }

    void Succeeded() { succeeded = true; }
    void Skipped() { skipped = true; }

private:
    Prewarm& prewarm;
    std::shared_ptr<DeviceInputs> inputs;
    std::atomic<std::uint64_t>& failed;
    bool computeJob;
    bool succeeded = false;
    bool skipped = false;
};

struct Job {
    std::function<void()> run;
    bool compute = false;
};

void submit(std::vector<Job>& jobs) {
    for (auto& job : jobs) {
        if (!job.run) continue;
        try {
            if (job.compute) SubmitComputePrebuild(std::move(job.run));
            else SubmitBackgroundPrebuild(std::move(job.run));
        } catch (const std::exception& error) {
            state().Error("queue", error.what());
        }
    }
}

thread_local bool prewarmingHere = false;

struct PrewarmingScope {
    PrewarmingScope() { prewarmingHere = true; }
    ~PrewarmingScope() { prewarmingHere = false; }
};

void scheduleGraphics(Prewarm& prewarm, const std::shared_ptr<DeviceInputs>& inputs, const std::shared_ptr<VulkanDevice>& device,
        const PipelineInputId& completedStageId, std::vector<Job>& jobs) {
    if (inputs->retired.load(std::memory_order_acquire)) return;
    const auto dependents = prewarm.dependentGraphics.find(completedStageId);
    if (dependents == prewarm.dependentGraphics.end()) return;
    for (const auto* listed : dependents->second) {
        const auto& recipe = *listed;
        if (inputs->scheduled.contains(recipe.id) ||
            !std::ranges::all_of(recipe.stages, [&](const auto& stage) { return inputs->translated.contains(stage.stageInputId); })) continue;
        std::vector<DeviceInputs::TranslatedStage> results;
        for (const auto& stage : recipe.stages) results.push_back(inputs->translated.at(stage.stageInputId));
        std::vector<std::byte> canonical;
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto identity = results[i].result->Identity();
            const std::uint32_t values[]{static_cast<std::uint32_t>(recipe.stages[i].stage), recipe.stages[i].pushConstantOffset};
            const auto bytes = std::as_bytes(std::span(values));
            canonical.insert(canonical.end(), bytes.begin(), bytes.end());
            const auto words = std::as_bytes(std::span(&identity, 1));
            canonical.insert(canonical.end(), words.begin(), words.end());
        }
        canonical.insert(canonical.end(), recipe.recipeBytes.begin(), recipe.recipeBytes.end());
        const auto hashes = ShaderRecompiler::HashBytes<2>(canonical, {0x5049505255000001ull, 0x9e3779b97f4a7c15ull});
        inputs->scheduled.insert(recipe.id);
        if (!inputs->scheduledGraphicsKeys.insert(PipelineInputId{hashes[0], hashes[1]}).second) {
            ++prewarm.graphicsRuntimeDeduped;
            continue;
        }
        jobs.emplace_back();
        jobs.back() = {[device, inputs, input = &recipe, results = std::move(results), &prewarm,
                        work = std::make_shared<Work>(prewarm, inputs, prewarm.graphicsFailed, false)] {
            if (inputs->retired.load(std::memory_order_acquire)) {
                work->Skipped();
                return;
            }
            try {
                const auto resolvedRecipe = Graphics::ResolvePortableGraphicsRecipe(*input);
                if (!resolvedRecipe) throw std::runtime_error("portable graphics recipe did not resolve");
                const auto& recipe = *resolvedRecipe;
                std::vector<Graphics::CompiledShader> shaders;
                for (std::size_t i = 0; i < results.size(); ++i) {
                    const auto& stage = input->stages[i];
                    const auto& translated = results[i];
                    if (translated.stage != stage.stage ||
                        (!translated.result->pushConstants.empty() && translated.pushOffset != stage.pushConstantOffset)) {
                        throw std::runtime_error("portable graphics stage does not match its recipe");
                    }
                    shaders.push_back({stage.stage, translated.result.get(), stage.pushConstantOffset});
                }
                PrewarmingScope prewarming;
                const auto context = device->graphicsContext();
                const auto layouts = Graphics::DescribeSetLayouts(context, shaders);
                bool created = false;
                std::uint64_t storeHash = 0;
                const auto built = Graphics::CachedPipeline(context, recipe.state, recipe.vertexInput, layouts.View(), shaders, recipe.attachmentLayout, &created, &storeHash);
                if (!built) throw std::runtime_error("portable graphics pipeline was not built");
                if (storeHash == 0) ++prewarm.graphicsUnretained;
                else if (created) ++prewarm.graphicsBuilt;
                else ++prewarm.graphicsPresent;
                work->Succeeded();
            } catch (const std::exception& error) {
                prewarm.Error("graphics prewarm", error.what());
            }
        }, false};
    }
}

const DeviceInputs::Registered* findShader(const DeviceInputs& inputs, const ShaderKey& key, Stage stage,
        const PipelineShaderSha256* abi = nullptr, const ShaderSnapshot* preferred = nullptr) {
    const auto it = inputs.shaders.find(key);
    if (it == inputs.shaders.end()) return nullptr;
    const DeviceInputs::Registered* first = nullptr;
    for (const auto& candidate : it->second) {
        if (!matchesStage(*candidate.snapshot, stage) || (abi && *abi != candidate.abi)) continue;
        if (candidate.snapshot.get() == preferred) return &candidate;
        if (!first) first = &candidate;
    }
    return first;
}

void scheduleStages(Prewarm& prewarm, const std::shared_ptr<DeviceInputs>& inputs, const std::shared_ptr<VulkanDevice>& device,
        const ShaderKey& key, std::vector<Job>& jobs) {
    const auto found = prewarm.dependentStages.find(key);
    if (found == prewarm.dependentStages.end()) return;
    for (const auto* listed : found->second) {
        const auto& input = listed->input;
        if (inputs->scheduled.contains(input.id) || input.gcnGuest != ShaderRecompiler::GcnGuestShaders()) continue;
        const ShaderKey primaryKey{input.shaderSource, input.shaderSha256};
        const auto* primary = findShader(*inputs, primaryKey, input.stage, &input.guestAbi);
        if (primary == nullptr) continue;
        std::vector<Snapshot> snapshots{primary->snapshot};
        std::vector<PortableLocalShader> linked;
        for (std::size_t i = 0; i < input.linkedShaders.size(); ++i) {
            const auto& ref = input.linkedShaders[i];
            const ShaderKey linkedKey{ref.shaderSource, ref.shaderSha256};
            const auto* local = findShader(*inputs, linkedKey, listed->linkedStages[i],
                ref.shaderSource == PortableShaderSource::Registered ? &ref.guestAbi : nullptr, primary->snapshot.get());
            if (!local) break;
            snapshots.push_back(local->snapshot);
            linked.push_back(localShader(*local->snapshot, listed->linkedStages[i], linkedKey, local->abi));
        }
        if (linked.size() != input.linkedShaders.size()) continue;
        const auto local = localShader(*primary->snapshot, input.stage, primaryKey, primary->abi);
        jobs.emplace_back();
        inputs->scheduled.insert(input.id);
        jobs.back() = {[device, inputs, input = &input, local, linked = std::move(linked), snapshots = std::move(snapshots),
                        &prewarm, work = std::make_shared<Work>(prewarm, inputs, prewarm.stageFailed, false)] {
            if (inputs->retired.load(std::memory_order_acquire)) {
                work->Skipped();
                return;
            }
            try {
                std::vector<const PortableLocalShader*> linkedPtrs;
                linkedPtrs.reserve(linked.size());
                for (const auto& item : linked) linkedPtrs.push_back(&item);
                auto resolved = Graphics::ResolvePortableStageInput(*input, &local, linkedPtrs, device->Target(), ShaderRecompiler::GcnGuestShaders());
                if (!resolved.Ok()) throw std::runtime_error("portable stage input did not resolve");
                auto& request = resolved.request->request;
                SnapshotRuntime memory(request, local.binary, request.context.memory, false);
                for (const auto& item : linked) memory.AddShader(item.binary);
                auto result = translate(request, memory);
                std::vector<Job> next;
                {
                    std::lock_guard lock(prewarm.mutex);
                    if (prewarm.record.empty() || prewarm.record == prewarm.list) inputs->stageIds.try_emplace(std::pair{input->stage, result->Identity()}, input->id);
                    inputs->translated.emplace(input->id, DeviceInputs::TranslatedStage{input->stage, request.layout.pushConstantOffsetBytes, std::move(result)});
                    scheduleGraphics(prewarm, inputs, device, input->id, next);
                }
                ++prewarm.stageTranslated;
                work->Succeeded();
                submit(next);
            } catch (const std::exception& error) {
                prewarm.Error("stage prewarm", error.what());
            }
        }, false};
    }
}

void registerSnapshot(const Snapshot& snapshot, const std::shared_ptr<VulkanDevice>& device) {
    auto& prewarm = state();
    if (!registeredShader(*snapshot)) return;
    const auto key = shaderKey(*snapshot);
    const auto abi = key.source != PortableShaderSource::Registered ? PipelineShaderSha256{} :
        snapshot->type == 0 ? guestAbi(*snapshot) : graphicsAbi(*snapshot);
    std::vector<Job> jobs;
    {
        std::lock_guard lock(prewarm.mutex);
        const auto inputs = deviceInputs(prewarm, *device);
        if (inputs->retired.load(std::memory_order_acquire)) return;
        auto& candidates = inputs->shaders[key];
        if (std::ranges::any_of(candidates, [&](const auto& candidate) { return candidate.snapshot == snapshot; })) return;
        candidates.push_back({snapshot, abi});
        if (const auto found = prewarm.compute.find(key.digest); snapshot->type == 0 && found != prewarm.compute.end()) {
            for (const auto& input : found->second) {
                if (input.guestAbi != abi || input.gcnGuest != ShaderRecompiler::GcnGuestShaders() ||
                    !inputs->scheduled.insert(input.id).second) continue;
                jobs.emplace_back();
                jobs.back() = {[snapshot, device, digest = key.digest, abi, input = &input, &prewarm,
                                inputs, work = std::make_shared<Work>(prewarm, inputs, prewarm.computeFailed, true)] {
                    if (inputs->retired.load(std::memory_order_acquire)) {
                        work->Skipped();
                        return;
                    }
                    try {
                        const auto local = registeredBinary(*snapshot);
                        const PortableLocalShader localShader{local, PortableShaderSource::Registered, digest, abi};
                        auto resolved = Graphics::ResolvePortableComputeInput(*input, &localShader, {}, ShaderRecompiler::GcnGuestShaders());
                        if (!resolved.Ok()) throw std::runtime_error("portable compute input did not resolve");
                        auto& request = resolved.request->request;
                        request.target = device->ComputeTarget(request.context.waveSize);
                        SnapshotRuntime memory(request, local, request.context.memory, false);
                        const auto result = translate(request, memory);
                        if (pushConstants(*result) != input->pushConstants) throw std::runtime_error("portable compute push-constant mode changed");
                        const auto ahead = device->ComputePipelineAhead(*result);
                        if (ahead == VulkanDevice::PipelineAhead::Start || !device->ComputePipelineReady(*result)) {
                            device->PrebuildComputePipeline(*result, request.shader.codeAddress, true);
                        }
                        if (!device->ComputePipelineReady(*result)) throw std::runtime_error("portable compute pipeline was not built");
                        ++prewarm.computeBuilt;
                        work->Succeeded();
                    } catch (const std::exception& error) {
                        prewarm.Error("compute prewarm", error.what());
                    }
                }, true};
            }
        }
        scheduleStages(prewarm, inputs, device, key, jobs);
    }
    submit(jobs);
}

}

bool PipelineInputsListing() {
    static const bool enabled = [] {
        const auto* path = std::getenv("APS5_PIPELINE_INPUTS_LIST");
        return path && *path;
    }();
    return enabled;
}

bool PipelineInputsPrewarming() { return prewarmingHere; }

PipelineInputsHoldMode ParsePipelineInputsHoldMode(const char* value) noexcept {
    if (value == nullptr) return PipelineInputsHoldMode::Off;
    if (std::strcmp(value, "compute") == 0) return PipelineInputsHoldMode::Compute;
    if (std::strcmp(value, "1") == 0 || std::strcmp(value, "all") == 0) return PipelineInputsHoldMode::All;
    return PipelineInputsHoldMode::Off;
}

namespace {

PipelineInputsHoldMode holdMode() {
    static const auto mode = [] {
        const auto* value = std::getenv("APS5_PIPELINE_INPUTS_HOLD");
        const auto parsed = ParsePipelineInputsHoldMode(value);
        if (value && parsed == PipelineInputsHoldMode::Off && *value != '\0' &&
            std::strcmp(value, "0") != 0 && std::strcmp(value, "off") != 0) {
            std::fprintf(stderr, "[pipeline-inputs] ignored APS5_PIPELINE_INPUTS_HOLD=%.64s\n", value);
        }
        return parsed;
    }();
    return mode;
}

const char* holdModeName(PipelineInputsHoldMode mode) {
    switch (mode) {
        case PipelineInputsHoldMode::Compute: return "compute";
        case PipelineInputsHoldMode::All: return "all";
        case PipelineInputsHoldMode::Off: break;
    }
    return "off";
}

}

bool PipelineInputsHolding() {
    return holdMode() != PipelineInputsHoldMode::Off;
}

void CancelPipelineInputsHold() noexcept {
    try {
        auto& prewarm = state();
        {
            std::lock_guard lock(prewarm.mutex);
            prewarm.stopping.store(true, std::memory_order_release);
        }
        prewarm.changed.notify_all();
    } catch (...) {
    }
}

std::mutex& PipelineInputsPresentationMutex() {
    static std::mutex mutex;
    return mutex;
}

void InitializePipelineInputs(const std::shared_ptr<VulkanDevice>& device) noexcept {
    if (!device || !PipelineInputsListing()) return;
    try {
        auto& prewarm = state();
        {
            std::lock_guard lock(prewarm.mutex);
            auto inputs = deviceInputs(prewarm, *device);
            if (inputs->builtins || inputs->retired.load(std::memory_order_acquire)) return;
            inputs->builtins = true;
        }
        registerSnapshot(std::make_shared<const ShaderSnapshot>(PrepareNullPixelProgram(*device, false)), device);
        for (const bool multisampled : {false, true}) {
            registerSnapshot(std::make_shared<const ShaderSnapshot>(PrepareDepthCopyPixelProgram(multisampled)), device);
            registerSnapshot(std::make_shared<const ShaderSnapshot>(PrepareStencilCopyPixelProgram(multisampled)), device);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[pipeline-inputs] built-ins skipped: %.240s\n", error.what());
    }
}

void PrewarmRegisteredPipelineInputs(const Snapshot& snapshot, const std::shared_ptr<VulkanDevice>& device) noexcept {
    if (!device || !PipelineInputsListing()) return;
    try {
        InitializePipelineInputs(device);
        registerSnapshot(snapshot, device);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[pipeline-inputs] registration skipped: %.240s\n", error.what());
    }
}

void RetirePipelineInputs(const VulkanDevice& device) {
    auto& prewarm = state();
    std::unique_lock lock(prewarm.mutex);
    const auto inputs = deviceInputs(prewarm, device);
    inputs->retired.store(true, std::memory_order_release);
    lock.unlock();
    prewarm.changed.notify_all();
    for (auto pending = inputs->pending.load(); pending != 0; pending = inputs->pending.load()) inputs->pending.wait(pending);
    lock.lock();
    prewarm.graphicsDevices.erase(device.Device());
    inputs->shaders.clear();
    inputs->translated.clear();
    inputs->stageIds.clear();
}

void HoldForPipelineInputsPrewarm(const std::shared_ptr<VulkanDevice>& device) noexcept {
    using namespace std::chrono_literals;
    if (!PipelineInputsHolding() || !PipelineInputsListing()) return;
    const auto mode = holdMode();
    auto& prewarm = state();
    const auto& globalPending = mode == PipelineInputsHoldMode::Compute ? prewarm.computePendingJobs : prewarm.pending;
    if (prewarm.stopping.load(std::memory_order_acquire) || globalPending.load(std::memory_order_relaxed) == 0) return;
    if (GuestMemory::GpuMutex().HeldByThisThread()) return;
    std::unique_lock lock(prewarm.mutex);
    const auto found = prewarm.devices.find(device->Serial());
    if (found == prewarm.devices.end()) return;
    const auto inputs = found->second;
    const bool computeOnly = mode == PipelineInputsHoldMode::Compute;
    const auto& pendingJobs = computeOnly ? inputs->computePending : inputs->pending;
    const auto& completedJobs = computeOnly ? inputs->computeCompleted : inputs->completed;
    const auto& queuedJobs = computeOnly ? inputs->computeQueued : inputs->queued;
    const char* label = computeOnly ? "PREWARM COMPUTE" : "PREWARM PIPELINES";
    const auto waiting = [&] {
        return pendingJobs.load(std::memory_order_relaxed) != 0 && !inputs->retired.load(std::memory_order_acquire) &&
            !prewarm.stopping.load(std::memory_order_acquire);
    };
    if (!waiting()) return;

    const auto started = Clock::now();
    auto progressAt = started;
    auto completed = completedJobs.load(std::memory_order_relaxed);
    bool timedOut = false;
    ++prewarm.holds;
    while (waiting()) {
        const auto now = Clock::now();
        const auto current = completedJobs.load(std::memory_order_relaxed);
        if (current != completed) {
            progressAt = now;
            completed = current;
        }
        if (now - progressAt >= 300s) {
            ++prewarm.holdTimeouts;
            timedOut = true;
            std::fprintf(stderr, "[pipeline-inputs] hold timed out mode=%s pending=%llu completed=%llu\n", holdModeName(mode),
                static_cast<unsigned long long>(pendingJobs.load()), static_cast<unsigned long long>(completed));
            break;
        }
        lock.unlock();
        try {
            std::unique_lock presentation(PipelineInputsPresentationMutex(), std::try_to_lock);
            if (presentation.owns_lock()) {
                std::unique_lock gpu(GuestMemory::GpuMutex(), std::try_to_lock);
                if (gpu.owns_lock() && device->PresentPrewarmStatus(completed, queuedJobs.load(std::memory_order_relaxed), label)) ++prewarm.holdPresents;
            }
        } catch (const std::exception& error) {
            prewarm.Error("hold presentation", error.what());
        }
        lock.lock();
        prewarm.changed.wait_for(lock, 100ms, [&] { return !waiting(); });
    }
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
    prewarm.holdMs.fetch_add(elapsedMs, std::memory_order_relaxed);
    std::fprintf(stderr, "[pipeline-inputs] hold-end mode=%s hold_ms=%llu completed=%llu queued=%llu pending=%llu timed_out=%u cancelled=%u\n",
        holdModeName(mode), static_cast<unsigned long long>(elapsedMs),
        static_cast<unsigned long long>(completedJobs.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(queuedJobs.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(pendingJobs.load(std::memory_order_relaxed)),
        static_cast<unsigned>(timedOut),
        static_cast<unsigned>(prewarm.stopping.load(std::memory_order_acquire) || inputs->retired.load(std::memory_order_acquire)));
}

void RecordComputePipelineInput(const ShaderSnapshot& snapshot, const ShaderRecompiler::RecompileRequest& source,
        ShaderRecompiler::MemoryRegionView captured, const ShaderRecompiler::RecompileResult& result) noexcept {
    try {
        auto& prewarm = state();
        if (prewarm.record.empty() || !registeredCompute(snapshot)) return;
        const auto registered = registeredBinary(snapshot);
        auto request = source;
        const auto codeOffset = (source.shader.codeAddress - registered.codeAddress) / sizeof(std::uint32_t);
        if (codeOffset >= registered.code.size() || !std::ranges::equal(registered.code.subspan(codeOffset), source.shader.code) ||
            !source.context.linkedCallFallbacks.empty()) return;
        request.shader.code = registered.code.subspan(codeOffset);
        const auto expected = Graphics::DescribedPipelineIdentity(result);
        if (expected.Empty()) return;
        const bool push = pushConstants(result);
        {
            std::lock_guard lock(prewarm.mutex);
            const auto key = ComputeOutputKey{expected, push, ShaderRecompiler::GcnGuestShaders()};
            if (prewarm.recordedComputeOutputs.contains(key) || !prewarm.observed.insert(key).second) return;
        }
        request.context.memory = {};
        SnapshotRuntime traced(request, registered, captured, true);
        static_cast<void>(translate(request, traced));
        const auto retained = traced.Retained();
        request.context.memory = retained;
        const auto abi = guestAbi(snapshot);
        const auto gcnGuest = ShaderRecompiler::GcnGuestShaders();
        const auto recipe = Graphics::MakePortableComputeInput(request, registered, abi, push, gcnGuest, expected);
        const PortableLocalShader localShader{registered, PortableShaderSource::Registered, recipe.shaderSha256, abi};
        auto check = Graphics::ResolvePortableComputeInput(recipe, &localShader, request.target, gcnGuest);
        if (!check.Ok()) throw std::runtime_error("portable compute request did not resolve");
        auto& verifiedRequest = check.request->request;
        SnapshotRuntime verified(verifiedRequest, registered, verifiedRequest.context.memory, false);
        const auto reproduced = translate(verifiedRequest, verified);
        if (Graphics::DescribedPipelineIdentity(*reproduced) != expected || pushConstants(*reproduced) != push) {
            throw std::runtime_error("portable compute request did not reproduce the dispatched pipeline");
        }
        const bool added = prewarm.Append(recipe, Graphics::AppendPortableComputeInput);
        {
            std::lock_guard lock(prewarm.mutex);
            prewarm.recordedComputeOutputs.insert(computeOutputKey(recipe));
        }
        if (added && prewarm.profile) {
            reportShaderRange(recipe.id, registered);
            std::fprintf(stderr, "[pipeline-inputs] record id=%016llx%016llx words=%zu regions=%zu\n",
                static_cast<unsigned long long>(recipe.id[1]), static_cast<unsigned long long>(recipe.id[0]), result.spirv.size(), retained.size());
        }
    } catch (const std::exception& error) {
        state().Error("record", error.what());
    }
}

void RecordGraphicsStageInput(const VulkanDevice& device, const ShaderRecompiler::RecompileRequest& source,
        std::span<const DrawProgram> programs, const Result& result) noexcept {
    try {
        auto& prewarm = state();
        if (prewarm.record.empty() || !source.graphics || source.graphics->emulateBarycentrics || result.Identity().Empty()) return;
        const auto identify = [&](const ShaderRecompiler::ShaderBinary& binary) -> const ShaderSnapshot& {
            const auto program = std::ranges::find_if(programs, [&](const auto& candidate) {
                return candidate.binary.stage == binary.stage && candidate.binary.codeAddress == binary.codeAddress &&
                    candidate.binary.headerAddress == binary.headerAddress;
            });
            if (program == programs.end() || !program->snapshot || !registeredShader(*program->snapshot)) {
                throw std::runtime_error("portable stage shader is not registered");
            }
            return *program->snapshot;
        };
        const auto identity = std::pair{source.shader.stage, result.Identity()};
        const auto outputKey = StageOutputKey{identity.first, identity.second, source.target.fixedPushSlots, ShaderRecompiler::GcnGuestShaders()};
        {
            std::lock_guard lock(prewarm.mutex);
            const auto inputs = deviceInputs(prewarm, device);
            if (inputs->stageIds.contains(identity) ||
                !prewarm.observedStages.emplace(device.Serial(), identity.first, identity.second).second) return;
            if (const auto recordedStage = prewarm.recordedStageOutputs.find(outputKey); recordedStage != prewarm.recordedStageOutputs.end()) {
                inputs->stageIds.try_emplace(identity, recordedStage->second);
                return;
            }
        }
        const auto& snapshot = identify(source.shader);
        const auto key = shaderKey(snapshot);
        const auto primary = localShader(snapshot, source.shader.stage, key,
            key.source == PortableShaderSource::Registered ? graphicsAbi(snapshot) : PipelineShaderSha256{});
        std::vector<PortableLocalShader> linked;
        for (const auto& program : source.graphics->linkedPrograms) {
            const auto& linkedSnapshot = identify(program.binary);
            const auto linkedKey = shaderKey(linkedSnapshot);
            linked.push_back(localShader(linkedSnapshot, program.binary.stage, linkedKey,
                linkedKey.source == PortableShaderSource::Registered ? graphicsAbi(linkedSnapshot) : PipelineShaderSha256{}));
        }
        auto request = source;
        request.context.memory = {};
        SnapshotRuntime traced(request, primary.binary, source.context.memory, true);
        for (const auto& item : linked) traced.AddShader(item.binary);
        static_cast<void>(translate(request, traced));
        const auto retained = traced.Retained();
        request.context.memory = retained;
        const auto gcnGuest = ShaderRecompiler::GcnGuestShaders();
        const auto input = Graphics::MakePortableStageInput(request, primary, linked, gcnGuest, identity.second);
        std::vector<const PortableLocalShader*> linkedPtrs;
        linkedPtrs.reserve(linked.size());
        for (const auto& item : linked) linkedPtrs.push_back(&item);
        auto check = Graphics::ResolvePortableStageInput(input, &primary, linkedPtrs, source.target, gcnGuest);
        if (!check.Ok()) throw std::runtime_error("portable stage request did not resolve");
        auto& verifiedRequest = check.request->request;
        SnapshotRuntime verified(verifiedRequest, primary.binary, verifiedRequest.context.memory, false);
        for (const auto& item : linked) verified.AddShader(item.binary);
        if (translate(verifiedRequest, verified)->Identity() != identity.second) {
            throw std::runtime_error("portable stage did not reproduce the draw shader");
        }
        if (prewarm.Append(input, Graphics::AppendPortableStageInput) && prewarm.profile) {
            reportShaderRange(input.id, primary.binary);
            for (const auto& item : linked) reportShaderRange(input.id, item.binary);
        }
        std::lock_guard lock(prewarm.mutex);
        const auto canonical = prewarm.recordedStageOutputs.try_emplace(stageOutputKey(input), input.id).first->second;
        deviceInputs(prewarm, device)->stageIds.try_emplace(identity, canonical);
    } catch (const std::exception& error) {
        state().Error("record stage", error.what());
    }
}

void RecordGraphicsPipelineInput(const Graphics::Context& context, const Graphics::State& graphics,
        const Graphics::VertexInputLayout& vertexInput, const Graphics::PipelineSetLayouts& layouts,
        std::span<const Graphics::CompiledShader> shaders, VkImageLayout attachmentLayout, std::uint64_t hash, bool hit) noexcept {
    try {
        auto& prewarm = state();
        if (prewarm.record.empty() && !prewarm.profile) return;
        const auto key = std::pair{context.device, hash};
        const bool generated = graphics.tessellationCapture != nullptr || std::ranges::any_of(shaders, [&](const auto& shader) {
            return Graphics::GeneratedPipelineStage(graphics, shader.stage);
        });
        std::vector<Graphics::PortableGraphicsStageRef> refs;
        {
            std::lock_guard lock(prewarm.mutex);
            if (prewarm.firstGraphicsUse.insert(key).second) {
                if (hit) ++prewarm.graphicsReady;
                else ++prewarm.graphicsAtUse;
                if (generated) ++prewarm.graphicsGenerated;
            }
            if (generated || prewarm.record.empty() || prewarm.recordedGraphicsKeys.contains(key)) return;
            const auto found = prewarm.graphicsDevices.find(context.device);
            if (found == prewarm.graphicsDevices.end()) return;
            for (const auto& shader : shaders) {
                if (!shader.program) return;
                const auto id = found->second->stageIds.find({shader.stage, shader.program->Identity()});
                if (id == found->second->stageIds.end()) return;
                refs.push_back({shader.stage, id->second, shader.pushConstantOffset});
            }
        }
        const auto recipe = Graphics::MakePortableGraphicsRecipe(
            Graphics::MakeGraphicsPipelineRecipe(graphics, vertexInput, layouts, shaders, attachmentLayout), refs);
        static_cast<void>(prewarm.Append(recipe, Graphics::AppendPortableGraphicsRecipe));
        std::lock_guard lock(prewarm.mutex);
        prewarm.recordedGraphicsKeys.insert(key);
    } catch (const std::exception& error) {
        state().Error("record graphics", error.what());
    }
}

void NoteComputePipelineInputUse(const VulkanDevice& device, const Result& result) {
    auto& prewarm = state();
    if (prewarm.record.empty() && prewarm.list.empty()) return;
    const auto identity = Graphics::DescribedPipelineIdentity(result);
    const bool push = pushConstants(result);
    {
        std::lock_guard lock(prewarm.mutex);
        if (!prewarm.firstComputeUse.emplace(device.Serial(), Prewarm::Pipeline{identity, push}).second) return;
    }
    const bool ready = device.ComputePipelineReady(result);
    if (ready) ++prewarm.computeReady;
    else ++prewarm.computePending;
    if (prewarm.profile) std::fprintf(stderr, "[pipeline-inputs] first-use identity=%016llx%016llx push=%u words=%zu state=%s\n",
        static_cast<unsigned long long>(identity.high), static_cast<unsigned long long>(identity.low),
        static_cast<unsigned>(push), result.spirv.size(), ready ? "ready" : "pending");
}

void ReportPipelineInputs() {
    auto& prewarm = state();
    if (prewarm.record.empty() && prewarm.list.empty() && !prewarm.profile) return;
    const auto count = [](const auto& counter) { return static_cast<unsigned long long>(counter.load(std::memory_order_relaxed)); };
    std::fprintf(stderr, "[pipeline-inputs] compute listed=%zu built=%llu ready_first_use=%llu pending_first_use=%llu failed=%llu dedup_compute=%llu\n",
        prewarm.computeListed, count(prewarm.computeBuilt), count(prewarm.computeReady), count(prewarm.computePending), count(prewarm.computeFailed),
        count(prewarm.computeDeduped));
    std::fprintf(stderr, "[pipeline-inputs] stages listed=%zu translated=%llu failed=%llu dedup_stages=%llu\n",
        prewarm.stages.size(), count(prewarm.stageTranslated), count(prewarm.stageFailed), count(prewarm.stagesDeduped));
    std::fprintf(stderr, "[pipeline-inputs] graphics listed=%zu built=%llu already_present=%llu ready_first_use=%llu at_use=%llu skipped_generated=%llu failed=%llu dedup_graphics=%llu runtime_dedup=%llu unretained=%llu\n",
        prewarm.graphics.size(), count(prewarm.graphicsBuilt), count(prewarm.graphicsPresent), count(prewarm.graphicsReady),
        count(prewarm.graphicsAtUse), count(prewarm.graphicsGenerated), count(prewarm.graphicsFailed),
        count(prewarm.graphicsDeduped), count(prewarm.graphicsRuntimeDeduped), count(prewarm.graphicsUnretained));
    std::fprintf(stderr, "[pipeline-inputs] hold holds=%llu hold_ms=%llu hold_timeouts=%llu progress_presents=%llu hold_mode=%s\n",
        count(prewarm.holds), count(prewarm.holdMs), count(prewarm.holdTimeouts), count(prewarm.holdPresents), holdModeName(holdMode()));
    std::fprintf(stderr, "[pipeline-inputs] jobs queued=%llu completed=%llu pending=%llu failed=%llu cancelled=%llu\n",
        count(prewarm.queued), count(prewarm.completed), count(prewarm.pending),
        count(prewarm.computeFailed) + count(prewarm.stageFailed) + count(prewarm.graphicsFailed),
        count(prewarm.cancelled));
}

}
