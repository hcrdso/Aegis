#include "piece_art.hpp"

#include <cstring>

namespace aegis {

PieceArt::PieceArt() {
    Gdiplus::GdiplusStartupInput input;
    if (Gdiplus::GdiplusStartup(&token,&input,nullptr) != Gdiplus::Ok) return;
    HMODULE module = GetModuleHandleW(nullptr);
    for (int i=0;i<int(sprites.size());++i) {
        HRSRC resource = FindResourceW(module,MAKEINTRESOURCEW(101+i),RT_RCDATA);
        if (!resource) continue;
        HGLOBAL handle = LoadResource(module,resource);
        DWORD size = SizeofResource(module,resource);
        const void* data = LockResource(handle);
        if (!data || !size) continue;
        HGLOBAL copy = GlobalAlloc(GMEM_MOVEABLE,size);
        if (!copy) continue;
        void* buffer = GlobalLock(copy);
        if (!buffer) { GlobalFree(copy); continue; }
        std::memcpy(buffer,data,size);
        GlobalUnlock(copy);
        auto& sprite = sprites[i];
        if (CreateStreamOnHGlobal(copy,TRUE,&sprite.stream) != S_OK) { GlobalFree(copy); continue; }
        sprite.bitmap = std::make_unique<Gdiplus::Bitmap>(sprite.stream);
    }
}

PieceArt::~PieceArt() {
    for (auto& sprite : sprites) {
        sprite.bitmap.reset();
        if (sprite.stream) sprite.stream->Release();
    }
    if (token) Gdiplus::GdiplusShutdown(token);
}

bool PieceArt::draw(HDC target,int piece,RECT square) const {
    if (piece < 0 || piece >= int(sprites.size())) return false;
    const auto& image = sprites[piece].bitmap;
    if (!image || image->GetLastStatus() != Gdiplus::Ok) return false;
    Gdiplus::Graphics graphics(target);
    graphics.SetInterpolationMode(Gdiplus::InterpolationModeHighQualityBicubic);
    graphics.SetPixelOffsetMode(Gdiplus::PixelOffsetModeHalf);
    auto rectangle = Gdiplus::Rect(int(square.left),int(square.top),int(square.right-square.left),int(square.bottom-square.top));
    return graphics.DrawImage(image.get(),rectangle) == Gdiplus::Ok;
}

}
