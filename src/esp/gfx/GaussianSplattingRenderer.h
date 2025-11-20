#pragma once

#include <string>
#include "esp/gfx/RenderCamera.h"
#include "esp/gfx/RenderTarget.h"

#include <Magnum/GL/Buffer.h>
#include <Magnum/GL/OpenGL.h>

#include <Magnum/GL/Mesh.h>
#include <Magnum/Math/Matrix4.h>

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
struct cudaGraphicsResource;

class BufferCopyShader;

namespace esp {
namespace gfx {

class GaussianSplattingRenderer {
public:
    /**
     * @brief 构造函数，负责初始化内部状态和资源。
     */
    GaussianSplattingRenderer();

    /**
     * @brief 析构函数，负责释放所有分配的GPU资源。
     */
    ~GaussianSplattingRenderer();

    // 禁止拷贝构造和赋值，因为这个类管理着独占的GPU资源。
    GaussianSplattingRenderer(const GaussianSplattingRenderer&) = delete;
    GaussianSplattingRenderer& operator=(const GaussianSplattingRenderer&) = delete;

    /**
     * @brief 从.ply文件加载3D高斯球模型。
     *        这个函数将解析文件，对数据进行预处理，然后上传到GPU。
     * @param plyFilePath .ply文件的路径。
     */
    void loadFromFile(const std::string& plyFilePath);

    /**
     * @brief 执行核心的渲染操作。
     *        它将使用加载的高斯球数据，根据给定的相机视角，
     *        将渲染结果写入到目标RenderTarget中。
     * @param camera 提供视图和投影矩阵的相机。
     * @param target 渲染结果（RGB和Depth）将被写入的目标画布。
     */
    void render(RenderCamera& camera, RenderTarget& target);

    bool hasGaussians() const { return numGaussians_ > 0; }

private:
    float* d_background_ = nullptr;
    float* d_viewmatrix_ = nullptr;
    float* d_projmatrix_ = nullptr;
    float* d_cam_pos_ = nullptr;

    void* d_geom_buffer_ = nullptr;
    size_t alloc_geom_ = 0;

    void* d_binning_buffer_ = nullptr;
    size_t alloc_binning_ = 0;

    void* d_img_buffer_ = nullptr;
    size_t alloc_img_ = 0;

    // 高斯球的数量
    unsigned int numGaussians_ = 0;

    Magnum::GL::Buffer glBuffer_{};            
    cudaGraphicsResource* cudaBufferResource_ = nullptr; // CUDA-OpenGL互操作资源句柄
    bool useInterop_ = true;                     // 标记是否成功使用互操作
    
    void* d_fallbackBuffer_ = nullptr;           // 在GPU上分配的纯CUDA内存
    std::vector<char> h_fallbackBuffer_{};       // 在CPU上用于中转的内存

    float* d_positions_ = nullptr;
    float* d_opacities_ = nullptr;
    float* d_scales_ = nullptr;
    float* d_rotations_ = nullptr;
    float* d_shs_ = nullptr;         // 球谐函数系数

    std::unique_ptr<BufferCopyShader> bufferCopyShader_;
    Magnum::GL::Mesh fullscreenQuad_;

    cudaStream_t stream_ = nullptr;

    int shDegree_{0};
    int numShCoeffs_{0};

}; // class GaussianSplattingRenderer

} // namespace gfx
} // namespace esp