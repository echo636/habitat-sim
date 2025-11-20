#pragma once

#include <Magnum/GL/AbstractShaderProgram.h>
#include <Magnum/GL/GL.h>

class BufferCopyShader : public Magnum::GL::AbstractShaderProgram {
public:
    using Position = Magnum::GL::Attribute<0, Magnum::Vector2>;
    using TextureCoordinates = Magnum::GL::Attribute<1, Magnum::Vector2>;
    enum : Magnum::Int {
        FlipUniform = 0,
        WidthUniform = 1,
        HeightUniform = 2,
    };

    explicit BufferCopyShader();

    BufferCopyShader& setFlip(bool flip);
    BufferCopyShader& setWidth(int width);
    BufferCopyShader& setHeight(int height);

private:
};