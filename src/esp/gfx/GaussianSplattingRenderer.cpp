#include "GaussianSplattingRenderer.h"
#include "BufferCopyShader.h"

#include <vector>
#include <cmath> // For exp, log, etc.
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric> 
#include <cstring>

#include <Magnum/GL/Texture.h>
#include <Magnum/GL/Renderbuffer.h>
#include <Magnum/GL/Context.h>
#include <Corrade/Containers/ArrayView.h> 
#include <Magnum/GL/Shader.h>
#include <Magnum/GL/Version.h>
#include <Corrade/Containers/String.h>
#include <Corrade/Utility/Path.h> 
#include <Corrade/Utility/Resource.h>
#include <Corrade/Containers/Array.h>
#include <Magnum/GL/Buffer.h>
#include <Magnum/GL/Mesh.h>
#include <Magnum/Primitives/Square.h> 
#include <Magnum/Trade/MeshData.h>   

// CUDA相关
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include "esp/core/Check.h"
#include "esp/core/Logging.h"
#include "./utils.h"
#include "tinyply.h" 

// CUDA光栅化器
#include "gs_rasterizer/rasterizer.h" 

#define CUDA_CHECK(call)                                             \
  do {                                                               \
    cudaError_t error = call;                                        \
    if (error != cudaSuccess) {                                      \
      ESP_ERROR() << "CUDA error in" << __FILE__ << ":" << __LINE__   \
                  << " - " << cudaGetErrorString(error);             \
      throw std::runtime_error("CUDA call failed.");                 \
    }                                                                \
  } while (0)

namespace esp {
namespace gfx {

#pragma pack(push, 1)
struct RichPoint {
    float pos[3];
    float n[3];
    float shs[3 + 45]; 
    float opacity;
    float scale[3];
    float rot[4];
};
#pragma pack(pop)

GaussianSplattingRenderer::GaussianSplattingRenderer() {
    ESP_DEBUG() << "Initializing GaussianSplattingRenderer...";

    ESP_VERY_VERBOSE() << "Creating CUDA stream...";
    CUDA_CHECK(cudaStreamCreate(&stream_));
    ESP_VERY_VERBOSE() << "CUDA stream created successfully.";

    ESP_VERY_VERBOSE() << "Initializing OpenGL resources for SIBR buffer copy method...";

    CUDA_CHECK(cudaMalloc(&d_background_, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_viewmatrix_, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_projmatrix_, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cam_pos_, 3 * sizeof(float)));

    bufferCopyShader_ = std::make_unique<BufferCopyShader>();
    
    struct Vertex {
        Magnum::Vector2 position;
        Magnum::Vector2 texCoord;
    };
    const Vertex vertices[] = {
        {{-1.0f, -1.0f}, {0.0f, 0.0f}}, // 左下
        {{ 1.0f, -1.0f}, {1.0f, 0.0f}}, // 右下
        {{-1.0f,  1.0f}, {0.0f, 1.0f}}, // 左上
        {{ 1.0f,  1.0f}, {1.0f, 1.0f}}  // 右上
    };
    
    const Magnum::UnsignedInt indices[] = {
        0, 1, 2, // 第一个三角形
        2, 1, 3  // 第二个三角形
    };

    Magnum::GL::Buffer vertexBuffer;
    vertexBuffer.setData(vertices, Magnum::GL::BufferUsage::StaticDraw);

    Magnum::GL::Buffer indexBuffer;
    indexBuffer.setData(indices, Magnum::GL::BufferUsage::StaticDraw);

    // 配置 Mesh
    fullscreenQuad_.setCount(Corrade::Containers::arraySize(indices))
        .addVertexBuffer(std::move(vertexBuffer), 0,
            BufferCopyShader::Position{},
            BufferCopyShader::TextureCoordinates{})
        .setIndexBuffer(std::move(indexBuffer), 0, Magnum::GL::MeshIndexType::UnsignedInt);
}

GaussianSplattingRenderer::~GaussianSplattingRenderer() {
    ESP_DEBUG() << "Deconstructing GaussianSplattingRenderer...";

    ESP_VERY_VERBOSE() << "Freeing Gaussian attribute buffers on GPU...";
    if (d_positions_) {
        CUDA_CHECK(cudaFree(d_positions_));
        d_positions_ = nullptr;
    }
    if (d_opacities_) {
        CUDA_CHECK(cudaFree(d_opacities_));
        d_opacities_ = nullptr;
    }
    if (d_scales_) {
        CUDA_CHECK(cudaFree(d_scales_));
        d_scales_ = nullptr;
    }
    if (d_rotations_) {
        CUDA_CHECK(cudaFree(d_rotations_));
        d_rotations_ = nullptr;
    }
    if (d_shs_) {
        CUDA_CHECK(cudaFree(d_shs_));
        d_shs_ = nullptr;
    }

    ESP_VERY_VERBOSE() << "Freeing GPU workspace memory...";

    ESP_VERY_VERBOSE() << "Destroying CUDA stream...";
    if (stream_) {
        CUDA_CHECK(cudaStreamDestroy(stream_));
        stream_ = nullptr;
    }

    ESP_VERY_VERBOSE() << "Cleaning up SIBR buffer copy method resources...";

    if (cudaBufferResource_) {
        
        CUDA_CHECK(cudaGraphicsUnregisterResource(cudaBufferResource_));
        cudaBufferResource_ = nullptr;
        ESP_VERY_VERBOSE() << "Unregistered CUDA-OpenGL buffer resource.";
    }
    
    if (d_fallbackBuffer_) {
        CUDA_CHECK(cudaFree(d_fallbackBuffer_));
        d_fallbackBuffer_ = nullptr;
        ESP_VERY_VERBOSE() << "Freed CUDA fallback buffer.";
    }

    if(d_background_) cudaFree(d_background_);
    if(d_viewmatrix_) cudaFree(d_viewmatrix_);
    if(d_projmatrix_) cudaFree(d_projmatrix_);
    if(d_cam_pos_) cudaFree(d_cam_pos_);

    if (d_geom_buffer_) {
        CUDA_CHECK(cudaFree(d_geom_buffer_));
        d_geom_buffer_ = nullptr;
    }
    if (d_binning_buffer_) {
        CUDA_CHECK(cudaFree(d_binning_buffer_));
        d_binning_buffer_ = nullptr;
    }
    if (d_img_buffer_) {
        CUDA_CHECK(cudaFree(d_img_buffer_));
        d_img_buffer_ = nullptr;
    }


    ESP_DEBUG() << "GaussianSplattingRenderer deconstructed successfully.";
}

void GaussianSplattingRenderer::loadFromFile(const std::string& plyFilePath) {
    const Mn::Matrix4 worldTransform = Mn::Matrix4(
        Mn::Vector4( 1.0f,  0.0f,  0.0f, 0.0f),  // X不变
        Mn::Vector4( 0.0f,  0.0f, -1.0f, 0.0f),  // Y → -Z
        Mn::Vector4( 0.0f,  1.0f,  0.0f, 0.0f),  // Z → Y
        Mn::Vector4( 0.0f,  0.0f,  0.0f, 1.0f)
    );
    const Mn::Matrix3x3 rotationTransform = worldTransform.rotation();

     
        std::ifstream ss(plyFilePath, std::ios::binary);
        if (ss.fail()) {
            throw std::runtime_error("Failed to open PLY file: " + plyFilePath);
        }

        tinyply::PlyFile file;
        file.parse_header(ss);

        // 读取所有顶点属性到一个连续的缓冲区中
        std::shared_ptr<tinyply::PlyData> vertices_ply;
        std::vector<std::string> required_props = {
            "x", "y", "z", "nx", "ny", "nz",
            "f_dc_0", "f_dc_1", "f_dc_2"};
        for (int i = 0; i < 45; ++i) { required_props.push_back("f_rest_" + std::to_string(i)); }
        required_props.insert(required_props.end(), {
            "opacity", "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3"});
        vertices_ply = file.request_properties_from_element("vertex", required_props);
        file.read(ss);

        const unsigned int vertexCount = vertices_ply->count;
        numGaussians_ = vertexCount;
        shDegree_ = 3; 
        numShCoeffs_ = 16;
        ESP_DEBUG() << "Loaded" << vertexCount << "Gaussians from PLY file.";

        const RichPoint* points_AoS = reinterpret_cast<const RichPoint*>(vertices_ply->buffer.get());

        // Morton 排序
        ESP_VERY_VERBOSE() << "Part A: Performing Morton sorting...";
        
        // 计算包围盒
        Mn::Vector3 minn(std::numeric_limits<float>::max());
        Mn::Vector3 maxx(std::numeric_limits<float>::lowest());
        for (unsigned int i = 0; i < vertexCount; i++) {
            maxx = Mn::Math::max(maxx, Mn::Vector3(points_AoS[i].pos));
            minn = Mn::Math::min(minn, Mn::Vector3(points_AoS[i].pos));
        }

        // 为每个点计算 Morton 码
        std::vector<std::pair<uint64_t, int>> morton_map(vertexCount);
        for (unsigned int i = 0; i < vertexCount; i++) {
            Mn::Vector3 rel = (Mn::Vector3(points_AoS[i].pos) - minn) / (maxx - minn);
            Mn::Vector3 scaled = ((float((1 << 21) - 1)) * rel);
            Mn::Vector3i xyz = Mn::Vector3i(scaled);

            uint64_t code = 0;
            for (int j = 0; j < 21; j++) {
                code |= (static_cast<uint64_t>(xyz.x() & (1 << j))) << (2 * j + 0);
                code |= (static_cast<uint64_t>(xyz.y() & (1 << j))) << (2 * j + 1);
                code |= (static_cast<uint64_t>(xyz.z() & (1 << j))) << (2 * j + 2);
            }
            morton_map[i] = {code, i};
        }

        // 排序
        std::sort(morton_map.begin(), morton_map.end());


        ESP_VERY_VERBOSE() << "Part B: Pre-processing and populating SoA vectors in sorted order...";

        std::vector<float> cpu_positions(vertexCount * 3);
        std::vector<float> cpu_opacities(vertexCount);
        std::vector<float> cpu_scales(vertexCount * 3);
        std::vector<float> cpu_rotations(vertexCount * 4);
        std::vector<float> cpu_shs(vertexCount * numShCoeffs_ * 3);

        for (unsigned int k = 0; k < vertexCount; ++k) {
            const int original_index = morton_map[k].second;
            const RichPoint& p = points_AoS[original_index];

            Mn::Vector3 original_pos(p.pos[0], p.pos[1], p.pos[2]);
            Mn::Vector3 transformed_pos = worldTransform.transformPoint(original_pos);
            
            cpu_positions[k * 3 + 0] = transformed_pos.x();
            cpu_positions[k * 3 + 1] = transformed_pos.y();
            cpu_positions[k * 3 + 2] = transformed_pos.z();
 
            Mn::Quaternion original_rot({p.rot[1], p.rot[2], p.rot[3]}, p.rot[0]);
            
            Mn::Quaternion transform_quat = Mn::Quaternion::fromMatrix(rotationTransform);
            Mn::Quaternion transformed_rot = (transform_quat * original_rot).normalized(); 

            cpu_rotations[k * 4 + 0] = transformed_rot.scalar();   // w
            cpu_rotations[k * 4 + 1] = transformed_rot.vector().x(); // x
            cpu_rotations[k * 4 + 2] = transformed_rot.vector().y(); // y
            cpu_rotations[k * 4 + 3] = transformed_rot.vector().z(); // z

            cpu_scales[k * 3 + 0] = std::exp(p.scale[0]);
            cpu_scales[k * 3 + 1] = std::exp(p.scale[1]);
            cpu_scales[k * 3 + 2] = std::exp(p.scale[2]);

            cpu_opacities[k] = 1.0f / (1.0f + std::exp(-p.opacity));

            cpu_shs[k * numShCoeffs_ * 3 + 0] = p.shs[0];
            cpu_shs[k * numShCoeffs_ * 3 + 1] = p.shs[1];
            cpu_shs[k * numShCoeffs_ * 3 + 2] = p.shs[2];

            for (int j = 1; j < numShCoeffs_; j++) {
                cpu_shs[k * numShCoeffs_ * 3 + j * 3 + 0] = p.shs[(j - 1) + 3];
                cpu_shs[k * numShCoeffs_ * 3 + j * 3 + 1] = p.shs[(j - 1) + numShCoeffs_ + 2];
                cpu_shs[k * numShCoeffs_ * 3 + j * 3 + 2] = p.shs[(j - 1) + 2 * numShCoeffs_ + 1];
            }
        }

    printf("MORTON SORTING DONE!\n");

    // 将处理后的数据上传到GPU 
    ESP_VERY_VERBOSE() << "Part C: Uploading data to GPU...";
    
    ESP_VERY_VERBOSE() << "Freeing existing GPU buffers if they exist...";
    if (d_positions_) { CUDA_CHECK(cudaFree(d_positions_)); d_positions_ = nullptr; }
    if (d_opacities_) { CUDA_CHECK(cudaFree(d_opacities_)); d_opacities_ = nullptr; }
    if (d_scales_) { CUDA_CHECK(cudaFree(d_scales_)); d_scales_ = nullptr; }
    if (d_rotations_) { CUDA_CHECK(cudaFree(d_rotations_)); d_rotations_ = nullptr; }
    if (d_shs_) { CUDA_CHECK(cudaFree(d_shs_)); d_shs_ = nullptr; }

    // 为每个属性分配新的GPU内存 
    ESP_VERY_VERBOSE() << "Allocating new GPU buffers...";
    CUDA_CHECK(cudaMalloc(&d_positions_, cpu_positions.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_opacities_, cpu_opacities.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scales_, cpu_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rotations_, cpu_rotations.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shs_, cpu_shs.size() * sizeof(float)));

    // 将CPU数据拷贝到GPU
    ESP_VERY_VERBOSE() << "Copying data from CPU to GPU...";
    CUDA_CHECK(cudaMemcpy(d_positions_, cpu_positions.data(), cpu_positions.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opacities_, cpu_opacities.data(), cpu_opacities.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales_, cpu_scales.data(), cpu_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rotations_, cpu_rotations.data(), cpu_rotations.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shs_, cpu_shs.data(), cpu_shs.size() * sizeof(float), cudaMemcpyHostToDevice));

    ESP_DEBUG() << "Gaussian Splatting model loaded to GPU successfully.";
    
    // 原始数据的包围盒
    Mn::Vector3 orig_min(std::numeric_limits<float>::max());
    Mn::Vector3 orig_max(std::numeric_limits<float>::lowest());
    for (unsigned int i = 0; i < vertexCount; i++) {
        Mn::Vector3 pos(points_AoS[i].pos);
        orig_min = Mn::Math::min(orig_min, pos);
        orig_max = Mn::Math::max(orig_max, pos);
    }
    
    // 转换后的包围盒
    std::vector<float> all_pos(numGaussians_ * 3);
    CUDA_CHECK(cudaMemcpy(all_pos.data(), d_positions_, 
                          all_pos.size() * sizeof(float), cudaMemcpyDeviceToHost));
    Mn::Vector3 new_min(std::numeric_limits<float>::max());
    Mn::Vector3 new_max(std::numeric_limits<float>::lowest());
    for (size_t i = 0; i < numGaussians_; i++) {
        Mn::Vector3 pos(all_pos[i*3], all_pos[i*3+1], all_pos[i*3+2]);
        new_min = Mn::Math::min(new_min, pos);
        new_max = Mn::Math::max(new_max, pos);
    }
}

void GaussianSplattingRenderer::render(RenderCamera& camera, RenderTarget& target) {
    if (numGaussians_ == 0) {
        ESP_WARNING() << "GaussianSplattingRenderer::render() called but no Gaussians are loaded. Skipping render.";
        return;
    }

    ESP_VERY_VERBOSE() << "Part A: Preparing input parameters for CUDA rasterizer...";
    const Mn::Matrix4& viewMatrixHabitat = camera.cameraMatrix();  // W2C
    const Mn::Matrix4& projMatrix = camera.projectionMatrix();
    const Mn::Vector2i& viewport = target.framebufferSize();
    const int width = viewport.x();
    const int height = viewport.y();
    const float tan_fovy = std::abs(1.0f / projMatrix[1][1]);
    const float tan_fovx = std::abs(1.0f / projMatrix[0][0]);

    // 坐标系转换
    Mn::Matrix4 c2wHabitat = viewMatrixHabitat.inverted();

    Mn::Matrix4 habitat_to_3dgs = Mn::Matrix4{
        {-1.0f,  0.0f,  0.0f,  0.0f},
        { 0.0f,  1.0f,  0.0f,  0.0f},
        { 0.0f,  0.0f, -1.0f,  0.0f},
        { 0.0f,  0.0f,  0.0f,  1.0f}
    };

    Mn::Matrix4 c2w_3dgs = c2wHabitat * habitat_to_3dgs;

    // 计算3DGS的W2C矩阵和相机位置
    const Mn::Matrix4 viewMatrixForCuda = c2w_3dgs.inverted();
    const Mn::Vector3 cam_pos_world = c2w_3dgs.translation();

    Mn::Matrix4 viewProjMatrixForCuda = projMatrix * viewMatrixForCuda;

    ESP_VERY_VERBOSE() << "Part B: Setting up CUDA-OpenGL Buffer Interop...";

    const auto requiredBufferSize = static_cast<std::size_t>(width) * height * 3 * sizeof(float);

    if (glBuffer_.size() != requiredBufferSize) {
        ESP_DEBUG() << "Viewport size changed to " << width << "x" << height
                    << ". Recreating OpenGL buffer and CUDA resources.";
        
        // 如果旧的CUDA资源存在，先清理它们
        if (cudaBufferResource_) {
            CUDA_CHECK(cudaGraphicsUnregisterResource(cudaBufferResource_));
            cudaBufferResource_ = nullptr;
        }
        if (d_fallbackBuffer_) {
            CUDA_CHECK(cudaFree(d_fallbackBuffer_));
            d_fallbackBuffer_ = nullptr;
            h_fallbackBuffer_.clear();
        }

        glBuffer_.setData({nullptr, (std::size_t)requiredBufferSize}, Magnum::GL::BufferUsage::DynamicDraw);
        ESP_VERY_VERBOSE() << "Created new OpenGL buffer with size: " << requiredBufferSize << " bytes.";

        cudaError_t err = cudaGraphicsGLRegisterBuffer(&cudaBufferResource_, glBuffer_.id(), cudaGraphicsRegisterFlagsWriteDiscard);
        
        if (err != cudaSuccess) {
            ESP_WARNING() << "Failed to register OpenGL buffer with CUDA: " << cudaGetErrorString(err)
                        << ". Falling back to slower CPU roundtrip method.";
            useInterop_ = false;
            
            CUDA_CHECK(cudaMalloc(&d_fallbackBuffer_, requiredBufferSize));
            h_fallbackBuffer_.resize(requiredBufferSize);
            ESP_VERY_VERBOSE() << "Allocated fallback CUDA and CPU buffers.";
        } else {
            ESP_DEBUG() << "Successfully registered new OpenGL buffer with CUDA.";
            useInterop_ = true;
        }
    }

    void* d_image_output_ptr = nullptr;
    if (useInterop_) {
        ESP_VERY_VERBOSE() << "Mapping buffer resource for CUDA access...";
        CUDA_CHECK(cudaGraphicsMapResources(1, &cudaBufferResource_, stream_));
        size_t mapped_size = 0;
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(&d_image_output_ptr, &mapped_size, cudaBufferResource_));
        ESP_CHECK(mapped_size >= requiredBufferSize, "Mapped CUDA pointer size is smaller than required buffer size.");
    } else {
        printf("Using fallback CUDA buffer\n");
        d_image_output_ptr = d_fallbackBuffer_;
    }

    auto geom_buffer_manager = 
        [this](size_t size) -> char* {
            if (size > this->alloc_geom_) {
                if (this->d_geom_buffer_) CUDA_CHECK(cudaFree(this->d_geom_buffer_));
                CUDA_CHECK(cudaMalloc(&this->d_geom_buffer_, size * 2)); 
                this->alloc_geom_ = size * 2;
            }
            return static_cast<char*>(this->d_geom_buffer_);
        };    const Mn::Matrix4& mat = camera.cameraMatrix();

    auto binning_buffer_manager = 
        [this](size_t size) -> char* {
            if (size > this->alloc_binning_) {
                if (this->d_binning_buffer_) CUDA_CHECK(cudaFree(this->d_binning_buffer_));
                CUDA_CHECK(cudaMalloc(&this->d_binning_buffer_, size * 2));
                this->alloc_binning_ = size * 2;
            }
            return static_cast<char*>(this->d_binning_buffer_);
        };

    auto img_buffer_manager = 
        [this](size_t size) -> char* {
            if (size > this->alloc_img_) {
                if (this->d_img_buffer_) CUDA_CHECK(cudaFree(this->d_img_buffer_));
                CUDA_CHECK(cudaMalloc(&this->d_img_buffer_, size * 2));
                this->alloc_img_ = size * 2;
            }
            return static_cast<char*>(this->d_img_buffer_);
        };

        
    ESP_VERY_VERBOSE() << "Part C: Invoking CUDA rasterizer...";
    
    const float background_color[3] = {0.0f, 0.0f, 0.0f}; 
    CUDA_CHECK(cudaMemcpy(d_background_, background_color, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_viewmatrix_, viewMatrixForCuda.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_projmatrix_, viewProjMatrixForCuda.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cam_pos_, cam_pos_world.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));


    const bool antialiasing = false;//antialiasing_;     

    float* d_out_color = static_cast<float*>(d_image_output_ptr);
    const float scale_modifier = 1.0f;

    //auto t_before_cuda = std::chrono::high_resolution_clock::now();
    CudaRasterizer::Rasterizer::forward(
        geom_buffer_manager,
        binning_buffer_manager,
        img_buffer_manager,
        //P, D, M,
        numGaussians_, shDegree_, numShCoeffs_,
        d_background_, 
        width, height,
        d_positions_,  
        d_shs_,       
        nullptr,       // colors_precomp
        d_opacities_,  
        d_scales_,     
        scale_modifier,
        d_rotations_,  
        nullptr,       // cov3D_precomp
        d_viewmatrix_, 
        d_projmatrix_, 
        d_cam_pos_,    
        tan_fovx, tan_fovy,
        false,         // prefiltered
        d_out_color,
        nullptr,       // depth
        antialiasing,
        nullptr,       // radii
        false          // debug
    );
    //CUDA_CHECK(cudaGetLastError()); 
    //CUDA_CHECK(cudaDeviceSynchronize()); 

    ESP_VERY_VERBOSE() << "Part D: Finalizing data transfer and drawing to screen...";

    if (useInterop_) {
        CUDA_CHECK(cudaGraphicsUnmapResources(1, &cudaBufferResource_, stream_));
    }

    target.renderEnter();

    CORRADE_INTERNAL_ASSERT(bufferCopyShader_ != nullptr);
    const auto size = target.framebufferSize();

    (*bufferCopyShader_)
        .setFlip(true)
        .setWidth(size.x())
        .setHeight(size.y());

    glBuffer_.bind(Magnum::GL::Buffer::Target::ShaderStorage, 0);

    fullscreenQuad_.draw(*bufferCopyShader_);
    }


} // namespace gfx
} // namespace esp