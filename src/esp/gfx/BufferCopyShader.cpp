#include "BufferCopyShader.h"
#include <Magnum/GL/Shader.h>
#include <Magnum/GL/Version.h>
#include <Corrade/Containers/Reference.h>
#include <Corrade/Utility/Resource.h>

BufferCopyShader::BufferCopyShader() {
    const Corrade::Utility::Resource rs("gfx-shaders"); 

    Magnum::GL::Shader vert{Magnum::GL::Version::GL450, Magnum::GL::Shader::Type::Vertex};
    Magnum::GL::Shader frag{Magnum::GL::Version::GL450, Magnum::GL::Shader::Type::Fragment};

    vert.addSource(rs.getString("copy.vert"));
    frag.addSource(rs.getString("copy.frag"));

    // 编译
    CORRADE_INTERNAL_ASSERT_OUTPUT(Magnum::GL::Shader::compile({vert, frag}));

    // 链接到着色器程序
    attachShaders({vert, frag});
    CORRADE_INTERNAL_ASSERT_OUTPUT(link());
}

BufferCopyShader& BufferCopyShader::setFlip(bool flip) {
    setUniform(uniformLocation("flip"), flip);
    return *this;
}

BufferCopyShader& BufferCopyShader::setWidth(int width) {
    setUniform(uniformLocation("width"), width);
    return *this;
}

BufferCopyShader& BufferCopyShader::setHeight(int height) {
    setUniform(uniformLocation("height"), height);
    return *this;
}