#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_SHADERS_PIPELINEINPUTSPREWARM_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_SHADERS_PIPELINEINPUTSPREWARM_HPP

#include "Recompiler.hpp"
#include <vulkan/vulkan_core.h>
#include <memory>
#include <mutex>

namespace AgcDriver {
class VulkanDevice;

namespace Graphics {
struct Context;
struct State;
struct VertexInputLayout;
struct PipelineSetLayouts;
struct CompiledShader;
}

namespace DriverDetail {
struct ShaderSnapshot;
struct DrawProgram;

enum class PipelineInputsHoldMode { Off, Compute, All };

[[nodiscard]] PipelineInputsHoldMode ParsePipelineInputsHoldMode(const char* value) noexcept;
bool PipelineInputsListing();
bool PipelineInputsPrewarming();
bool PipelineInputsHolding();
void CancelPipelineInputsHold() noexcept;
std::mutex& PipelineInputsPresentationMutex();
void InitializePipelineInputs(const std::shared_ptr<VulkanDevice>& device) noexcept;
void RetirePipelineInputs(const VulkanDevice& device);
void HoldForPipelineInputsPrewarm(const std::shared_ptr<VulkanDevice>& device) noexcept;
void ReportPipelineInputs();
void RecordGraphicsStageInput(const VulkanDevice& device, const ShaderRecompiler::RecompileRequest& request,
    std::span<const DrawProgram> programs, const ShaderRecompiler::RecompileResult& result) noexcept;
void RecordGraphicsPipelineInput(const Graphics::Context& context, const Graphics::State& state,
    const Graphics::VertexInputLayout& vertexInput, const Graphics::PipelineSetLayouts& layouts,
    std::span<const Graphics::CompiledShader> shaders, VkImageLayout attachmentLayout, std::uint64_t hash, bool hit) noexcept;

void PrewarmRegisteredPipelineInputs(const std::shared_ptr<const ShaderSnapshot>& snapshot, const std::shared_ptr<VulkanDevice>& device) noexcept;
void RecordComputePipelineInput(const ShaderSnapshot& snapshot, const ShaderRecompiler::RecompileRequest& request,
    ShaderRecompiler::MemoryRegionView captured, const ShaderRecompiler::RecompileResult& result) noexcept;
void NoteComputePipelineInputUse(const VulkanDevice& device, const ShaderRecompiler::RecompileResult& result);

}
}

#endif
